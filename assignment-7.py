import asyncio
import random
import uuid

WORKERS = 4
JOBS = 10
FAILURE_RATE = 0.3
SHUTDOWN = None


class JobFailed(Exception):
    pass


async def process() -> None:
    await asyncio.sleep(random.uniform(0.5, 2.0))
    if random.random() < FAILURE_RATE:
        raise JobFailed("temporary processing error")


async def worker(
    name: str,
    queue: asyncio.Queue,
    results: dict[uuid.UUID, tuple[str, str]],
) -> None:
    while True:
        job_id = await queue.get()
        try:
            if job_id is SHUTDOWN:
                print(f"{name}: stopped")
                return
            print(f"{name}: got {job_id}")
            try:
                await process()
            except JobFailed as exc:
                results[job_id] = (name, f"failed: {exc}")
                print(f"{name}: failed {job_id}")
            except asyncio.CancelledError:
                results[job_id] = (name, "cancelled")
                print(f"{name}: cancelled on {job_id}")
                raise
            else:
                results[job_id] = (name, "done")
                print(f"{name}: done {job_id}")
        finally:
            queue.task_done()


async def main() -> None:
    queue: asyncio.Queue = asyncio.Queue()
    results: dict[uuid.UUID, tuple[str, str]] = {}
    workers = [asyncio.create_task(worker(f"Worker {i}", queue, results)) for i in range(WORKERS)]

    for _ in range(JOBS):
        await asyncio.sleep(random.uniform(0.1, 0.5))
        job_id = uuid.uuid4()
        await queue.put(job_id)
        print(f"Submitted: {job_id}")

    print("Awaiting for work to be done")
    await queue.join()

    for _ in workers:
        await queue.put(SHUTDOWN)
    await asyncio.gather(*workers)

    print(f"Queue empty: {queue.empty()}, all jobs completed: {len(results) == JOBS}")
    for job_id, (name, status) in results.items():
        print(f"{job_id}: {status} by {name}")

    failed = sum(1 for _, status in results.values() if status.startswith("failed"))
    print(f"Submitted {JOBS}, processed {len(results)}, failed {failed}")


if __name__ == "__main__":
    random.seed(444)
    asyncio.run(main())
