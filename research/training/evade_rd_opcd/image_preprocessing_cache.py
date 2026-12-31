"""Reuse native visual preprocessing for the same PIL image across a rollout group."""
from PIL import Image


class SingleImageCache:
    """Keep one native image-processor result, keyed by image object and call inputs."""
    def __init__(self, processor):
        self.processor=processor
        self.image=None
        self.kwargs=None
        self.result=None
        self.hits=0
        self.misses=0

    def __getattr__(self,name):
        return getattr(self.processor,name)

    def __call__(self,images,**kwargs):
        # Training uses one local image per call. Keep the native batch path.
        if not isinstance(images,list) or len(images)!=1 or not isinstance(images[0],Image.Image):
            return self.processor(images=images,**kwargs)
        image=images[0]
        if image is self.image and kwargs==self.kwargs:
            self.hits+=1
            return self.result
        result=self.processor(images=images,**kwargs)
        self.image,self.kwargs,self.result=image,kwargs.copy(),result
        self.misses+=1
        return result


def images_in_order(rows, load, pool=None):
    """Read one image ahead while the current prompt runs on GPU."""
    if pool is None:
        for row in rows:
            yield load(row)
        return
    iterator=iter(rows)
    first=next(iterator,None)
    if first is None:
        return
    future=pool.submit(load,first)
    for row in iterator:
        image=future.result()
        future=pool.submit(load,row)
        yield image
    yield future.result()
