"""Use the vendored veRL tensor LoRA loader with an isolated vLLM rollout process."""

import json
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory


class VerlRollout:
    def __init__(self, runtime, protocol, rank, limit, batch, seed=42):
        self.protocol = protocol
        self.rank = rank
        self.limit = limit
        self.directory = TemporaryDirectory(prefix="evade-rollout-", dir="/dev/shm")
        self.engine = None
        self.reply = None
        self.version = 0
        env = os.environ.copy()
        for key in ("PYTHONPATH", "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(key, None)
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")[rank]
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        response, send = os.pipe()
        self.reply = os.fdopen(response, "r")
        try:
            try:
                self.engine = subprocess.Popen(
                    [runtime, "-u", __file__, str(send), str(protocol.path["2B"]), str(batch),
                     str(limit), str(rank), str(seed)],
                    env=env, stdin=subprocess.PIPE, text=True, pass_fds=(send,),
                )
            finally:
                os.close(send)
            if self._receive(420) != {"ready": True}:
                raise RuntimeError("Unexpected veRL worker handshake")
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout=180):
        if not select.select([self.reply], [], [], timeout)[0]:
            raise TimeoutError("veRL rollout worker did not respond")
        line = self.reply.readline()
        if not line:
            raise RuntimeError(f"veRL worker exited, return code {self.engine.poll()}")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(message["error"])
        return message

    def close(self):
        if self.engine is not None:
            self.engine.stdin.close()
            try:
                self.engine.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.engine.kill()
                self.engine.wait()
        if self.reply is not None:
            self.reply.close()
        self.directory.cleanup()

    def sample(self, model, images):
        import torch
        import torch.distributed as dist
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        from protocol import STOPS
        from sampling import normalize_rollout

        self.version += 1
        adapter = [None]
        if self.rank == 0:
            folder = Path(self.directory.name)
            config = model.peft_config["default"]
            config.save_pretrained(folder)
            tensors = get_peft_model_state_dict(model, save_embedding_layers=False)
            if not tensors or any(not k.endswith((".lora_A.weight", ".lora_B.weight")) for k in tensors):
                raise RuntimeError("Rollout sync must contain only language LoRA A/B")
            staged_adapter = folder / "adapter_model.tmp"
            save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                       for k, v in tensors.items()}, staged_adapter)
            staged_adapter.replace(folder / "adapter_model.safetensors")
            adapter[0] = str(folder)
        if dist.is_initialized():
            dist.broadcast_object_list(adapter, src=0)
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos)
        prompt = self.protocol.render(self.protocol.messages(False))
        encoded = self.protocol.processor(text=[prompt] * len(images), images=images,
                                          padding=True, truncation=False, return_tensors="pt")
        ids = [row[mask.bool()].tolist() for row, mask in zip(encoded.input_ids, encoded.attention_mask, strict=True)]
        if any(len(row) > 8192 for row in ids):
            raise RuntimeError("Rollout prompt exceeds 8192 tokens")
        inputs = Path(self.directory.name) / "image_inputs.safetensors"
        staged_inputs = inputs.with_suffix(".tmp")
        save_file({"pixel_values": encoded.pixel_values.to(torch.bfloat16).contiguous(),
                   "image_grid_thw": encoded.image_grid_thw.contiguous()}, staged_inputs)
        staged_inputs.replace(inputs)
        request = dict(version=self.version, adapter=adapter[0], image_inputs=str(inputs),
                       prompt_ids=ids, image_token_id=self.protocol.processor.image_token_id,
                       stops=list(STOPS), eos=eos)
        self.engine.stdin.write(json.dumps(request) + "\n")
        self.engine.stdin.flush()
        result = self._receive()
        # Every worker has consumed this version before rank 0 may rewrite the buffer.
        if dist.is_initialized():
            dist.barrier()
        if result["version"] != self.version:
            raise RuntimeError("Stale rollout adapter version")
        tokenizer = self.protocol.tokenizer
        if result["prompt_ids"] != ids:
            raise RuntimeError("vLLM changed the preprocessed prompt token IDs")
        if len(result["rows"]) != len(images) or any(len(rows) != 4 for rows in result["rows"]):
            raise RuntimeError("veRL must return exactly four trajectories per prompt in request order")
        special = set(tokenizer.all_special_ids)
        grouped = []
        for items in result["rows"]:
            group = []
            for ids, ended_eos in items:
                if ended_eos:
                    ids.append(eos[0])
                rollout = normalize_rollout(ids, tokenizer, set(eos), model.generation_config.pad_token_id,
                                            special, self.limit, None)
                self.protocol.verify_tokens(self.protocol.answer_text(rollout["evidence"]))
                group.append(rollout)
            grouped.append(group)
        return grouped


def worker(result_fd, model_path, batch, limit, rank, seed):
    from safetensors.torch import load_file
    from verl.utils.vllm.utils import TensorLoRARequest, VLLMHijack
    from vllm import LLM, SamplingParams
    from vllm.inputs.engine import mm_input
    from vllm.model_executor.models.qwen2_vl import _create_qwen2vl_field_factory
    from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange

    os.set_inheritable(result_fd, False)
    with os.fdopen(result_fd, "w", buffering=1) as reply:
        VLLMHijack.hijack()
        size = {"shortest_edge": 32 * 32, "longest_edge": 448 * 448}
        engine = LLM(model=model_path, dtype="bfloat16", enable_lora=True, max_lora_rank=64,
                     max_loras=1, max_cpu_loras=1, max_model_len=8192 + limit,
                     max_num_seqs=batch * 4, max_num_batched_tokens=max(4096, batch * 512),
                     gpu_memory_utilization=.23, kv_cache_memory_bytes=2 * 1024**3,
                     limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_cache_gb=0,
                     mm_processor_kwargs={"size": size}, generation_config="vllm", seed=seed + rank)
        merge = engine.llm_engine.model_config.hf_config.vision_config.spatial_merge_size
        field_config = _create_qwen2vl_field_factory(merge)
        print(json.dumps({"ready": True}), file=reply)
        previous = 0
        for line in sys.stdin:
            try:
                request = json.loads(line)
                version = request["version"]
                if version != previous + 1:
                    raise RuntimeError(f"Expected adapter version {previous + 1}, received {version}")
                if previous:
                    engine.llm_engine.remove_lora(previous)
                folder = Path(request["adapter"])
                lora = TensorLoRARequest(
                    lora_name=f"student-{version}", lora_int_id=version, lora_path=str(folder),
                    peft_config=json.loads((folder / "adapter_config.json").read_text()),
                    lora_tensors=load_file(folder / "adapter_model.safetensors"),
                )
                engine.llm_engine.add_lora(lora)
                if version not in engine.llm_engine.list_loras():
                    raise RuntimeError(f"veRL worker did not activate adapter {version}")
                features = load_file(request["image_inputs"])
                image_args = MultiModalKwargsItems.from_hf_inputs(features, field_config(features))["image"]
                params = SamplingParams(n=4, temperature=1, top_p=1, top_k=-1, max_tokens=limit,
                                        stop=request["stops"], include_stop_str_in_output=True,
                                        stop_token_ids=request["eos"])
                for i, (ids, args) in enumerate(zip(request["prompt_ids"], image_args, strict=True)):
                    image_token = request["image_token_id"]
                    positions = [j for j, token in enumerate(ids) if token == image_token]
                    size = int(args["image_grid_thw"].data.prod()) // merge**2
                    if not positions or positions != list(range(positions[0], positions[0] + size)):
                        raise RuntimeError("Canonical image placeholder does not match its native image grid")
                    image_input = mm_input(
                        ids, MultiModalKwargsItems({"image": [args]}), {"image": [f"{version}-{i}"]},
                        {"image": [PlaceholderRange(positions[0], size)]},
                    )
                    engine._add_request(image_input, params, lora_request=lora)
                outputs = engine.wait_for_completion(use_tqdm=False)
                response = dict(
                    version=version,
                    prompt_ids=[output.prompt_token_ids for output in outputs],
                    rows=[[[list(item.token_ids), item.finish_reason == "stop" and
                            (item.stop_reason is None or item.stop_reason in request["eos"])]
                           for item in sorted(output.outputs, key=lambda item: item.index)] for output in outputs],
                )
                print(json.dumps(response), file=reply)
                previous = version
            except Exception as error:
                print(json.dumps({"error": repr(error)}), file=reply)
                raise


if __name__ == "__main__":
    fd, model, count, length, rank, seed = sys.argv[1:]
    worker(int(fd), model, int(count), int(length), int(rank), int(seed))
