import asyncio
import random
import uuid

WORKERS = 4
JOBS = 10

async def worker(queue: asyncio.Queue):
    while True:
       id = await queue.get()
       print(f"Got: {id}")
       if not isinstance(id, uuid.UUID):
           queue.task_done()
           print(f"Worker stoped")
           return
       await asyncio.sleep(random.uniform(0.5, 2.0))
       print(f"Done: {id}")
       queue.task_done()



async def main():
    queue = asyncio.Queue()
    asyncio.gather(*[worker(queue) for _ in range(WORKERS)])
    for _ in range(JOBS):
       await asyncio.sleep(random.uniform(0.5, 2.0))
       await queue.put(uuid.uuid4())
    for _ in range(WORKERS):
       await queue.put(None)
    print(f"Awaiting for work to be done")   
    await queue.join() 
   
if __name__ == "__main__":
    random.seed(444)
    asyncio.run(main())