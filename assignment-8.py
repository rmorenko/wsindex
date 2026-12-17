import asyncio
import random

FAILURE_RATE = 0.3
MAX_RETRIES = 5
BASE_DELAY = 2
TIMEOUT = 70

class TransientError (Exception):
    pass

class TriesExceeded (Exception):
    pass

class PermanentError (Exception):
    pass


async def simulate_api_call():
    await asyncio.sleep(random.uniform(0.2, 0.8))
    if random.random() < FAILURE_RATE:
        raise TransientError("Error")
    if random.random() < FAILURE_RATE / 2:
        raise PermanentError("Error")
    return "OK"
    


async def request_with_retry():
    async with asyncio.timeout(TIMEOUT):
        for count in range(MAX_RETRIES + 1):
            try:
                return await simulate_api_call()
            except TransientError as e:
                await asyncio.sleep(
                    BASE_DELAY * 2 ** count + random.uniform(-0.5, 0.5)
                )
        raise TriesExceeded()
        

async def main() -> None:
    pass

if __name__ == "__main__":
    random.seed(444)
    asyncio.run(main())