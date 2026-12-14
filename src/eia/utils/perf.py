from tqdm import tqdm
import time

def progress(handle=None, steps=None, total=None, desc="Processing"):
    if handle is None and total is not None:
        handle = tqdm(total=total, desc=desc)
        return handle
    elif handle is not None and steps is not None:
        handle.update(steps)
    elif handle is not None and steps is None:
        handle.close()

tags = None
def time_log(tag):
    global tags
    if tags is None:
        tags = []
    
    if len(tags) > 0 and tags[-1][0] == tag:
        now = time.time_ns()
        prev = tags.pop()
        print('[%s] %.1f ms' % (tag, (now-prev[1]) / 1e6))
    else:
        tags.append((tag, time.time_ns()))

processing_time = None
def processing_log(tag=None):
    global processing_time
    if processing_time is None:
        processing_time = time.time_ns()
        print(tag, '......', end='', flush=True)
    else:
        ms = (time.time_ns()-processing_time) / 1e6
        print(f'done! ({ms} ms)')
        processing_time = None