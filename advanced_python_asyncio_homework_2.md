# Advanced Python asyncio --- Homework 2

**Prerequisite:** Completed Assignments 1--6 from the previous homework.

**Python:** 3.11+

## Goal

Practise building real-world asynchronous systems, progressing from
worker pools and retry policies to supervised services, resource
management, pipelines, and distributed job execution.

Work through the assignments in order. Submit each implementation for
review before moving to the next assignment.

------------------------------------------------------------------------

## Assignment 7 --- Worker pool with a job queue

**Level:** Advanced

Build a worker pool that processes jobs submitted dynamically.

**Scenario:** You have a service receiving requests from multiple
clients. Requests are placed in a queue and processed by a fixed number
of workers.

### Requirements

1.  Create an `asyncio.Queue` for incoming jobs.
2.  Start four independent worker tasks.
3.  Allow jobs to be submitted while workers are already running.
4.  Each worker retrieves jobs using `queue.get()`.
5.  Call `queue.task_done()` after processing each job.
6.  Support a shutdown signal using sentinels.
7.  Wait for all submitted jobs to finish using `queue.join()`.

### Additional challenges

-   Assign unique IDs to jobs.
-   Record which worker processed each job.
-   Simulate occasional processing failures.
-   Ensure that a failed job doesn't permanently block `queue.join()`.

### Questions

-   What happens if you forget `task_done()`?
-   Can multiple workers retrieve the same job?
-   What happens if you cancel a worker while it is processing a job?
-   How do you distinguish an empty queue from a completed queue?

------------------------------------------------------------------------

## Assignment 8 --- Retry mechanism with exponential backoff

**Level:** Advanced+

Implement an asynchronous HTTP request executor with automatic retries.

**Scenario:** An external API sometimes responds with temporary errors.

### Requirements

1.  Implement an asynchronous function `request_with_retry()`.

2.  Simulate an API that randomly fails.

3.  Retry failed requests up to five times.

4.  Use exponential backoff:

    `delay(n) = base * 2**n`

5.  Add random jitter to prevent synchronized retries.

6.  Support a maximum overall execution time.

7.  Do not retry permanent errors.

### Additional challenges

-   Support different retry policies for different exception types.
-   Implement a circuit breaker that temporarily stops requests after
    repeated failures.
-   Reset the circuit breaker after a successful request.
-   Ensure cancellation interrupts the retry process immediately.

### Questions

-   Why is exponential backoff useful?
-   Why is jitter important?
-   How do retries interact with cancellation?
-   What is the difference between retrying an operation and retrying an
    idempotent operation?

------------------------------------------------------------------------

## Assignment 9 --- Producer-consumer system with backpressure

**Level:** Advanced+

Build a system that downloads and processes a large number of documents.

**Scenario:** Documents arrive faster than they can be processed. You
must prevent unbounded memory consumption.

### Requirements

1.  Create multiple producers.
2.  Create multiple consumers.
3.  Use a bounded `asyncio.Queue`.
4.  Producers must wait when the queue is full.
5.  Consumers process documents asynchronously.
6.  Track the number of submitted, processed, and failed documents.
7.  Implement graceful shutdown.

### Additional challenges

-   Allow producers to be stopped independently.
-   Implement priority jobs.
-   Support temporary consumer failures.
-   Measure queue waiting time and processing time.

### Questions

-   What is backpressure?
-   Why is an unbounded queue potentially dangerous?
-   How does `Queue(maxsize=N)` influence producer behavior?
-   What happens if all consumers fail?

------------------------------------------------------------------------

## Assignment 10 --- Task supervision and automatic recovery

**Level:** Advanced+

Build a supervisor that monitors long-running background tasks.

**Scenario:** Your application has several background services that
should always be running.

Examples:

-   Database connection monitor
-   Message queue listener
-   Periodic health checker
-   Cache synchronization worker

### Requirements

1.  Each service runs as an independent coroutine.
2.  A supervisor monitors their status.
3.  If a service unexpectedly terminates, restart it.
4.  Limit the number of restart attempts.
5.  Implement a restart delay.
6.  Support graceful application shutdown.
7.  Distinguish between normal termination and unexpected failure.

### Additional challenges

-   Implement a restart budget over a rolling time window.
-   Add health checks separate from task status.
-   Prevent restart storms.
-   Record restart history.

### Questions

-   Is a task being alive equivalent to the service being healthy?
-   How would you prevent infinite restart loops?
-   What happens if the supervisor itself is cancelled?
-   Should a service restart if it terminates successfully?

------------------------------------------------------------------------

## Assignment 11 --- Async resource management

**Level:** Advanced+

Implement an asynchronous connection pool.

**Scenario:** Your application needs to manage a limited number of
connections to an external service.

### Requirements

1.  Implement an asynchronous connection pool.
2.  Allow no more than five simultaneous connections.
3.  Implement `async with` support.
4.  Return connections to the pool after use.
5.  Handle exceptions inside the context manager.
6.  Handle cancellation while waiting for a connection.
7.  Close all connections during shutdown.

### Additional challenges

-   Detect stale connections.
-   Recreate broken connections.
-   Implement connection acquisition timeouts.
-   Track connection utilization.
-   Prevent connections from being returned twice.

### Questions

-   What is the difference between `__aenter__` and `__aexit__`?
-   Why is `finally` important in resource management?
-   What happens if cancellation occurs during `__aenter__`?
-   How do you guarantee that a connection is not leaked?

------------------------------------------------------------------------

## Assignment 12 --- Build an asynchronous pipeline

**Level:** Expert

Build a multi-stage processing pipeline.

**Scenario:** Documents pass through four independently running stages:

1.  **Download:** Fetch documents concurrently.
2.  **Parse:** Extract structured data.
3.  **Validate:** Validate extracted information.
4.  **Store:** Persist results.

### Requirements

1.  Each stage runs independently.
2.  Each stage has its own worker pool.
3.  Stages communicate through bounded queues.
4.  Each document has a unique ID.
5.  Failures must be isolated and recorded.
6.  Implement graceful shutdown.
7.  Prevent documents from being silently lost.
8.  Ensure that the pipeline doesn't deadlock.

### Additional challenges

-   Implement per-stage timeouts.
-   Support retrying individual stages.
-   Implement pipeline cancellation.
-   Track document lifecycle and processing status.
-   Allow the number of workers per stage to be configured dynamically.

### Questions

-   How do you propagate failures between stages?
-   How do you guarantee that every document reaches a terminal state?
-   How can a pipeline deadlock?
-   How would you implement exactly-once processing?

------------------------------------------------------------------------

## Assignment 13 --- Async distributed job execution

**Level:** Expert+

Build a simplified distributed task execution system.

**Scenario:** Multiple application instances execute jobs submitted by
clients.

### Requirements

1.  Implement a job submission API using an asynchronous web framework.
2.  Return a job ID immediately.
3.  Execute jobs in background workers.
4.  Store job status independently of worker memory.
5.  Allow clients to query job status.
6.  Support cancellation requests.
7.  Recover unfinished jobs after application restart.

### Additional challenges

-   Implement job leases.
-   Handle workers crashing while holding jobs.
-   Prevent two workers from executing the same job simultaneously.
-   Implement retry policies.
-   Support jobs that execute for several hours.

### Questions

-   Why isn't `asyncio.create_task()` sufficient for durable background
    jobs?
-   What happens when the process crashes?
-   How would you coordinate workers across multiple processes?
-   What is the difference between at-least-once and exactly-once
    delivery?

------------------------------------------------------------------------

## Suggested progression

  Assignment   Main concepts
  ------------ --------------------------------------
  7            Worker pools and queues
  8            Retry policies and circuit breakers
  9            Backpressure
  10           Supervision and recovery
  11           Async resource management
  12           Multi-stage pipelines
  13           Distributed execution and durability

## Working agreement

-   Complete assignments sequentially.
-   Submit your implementation for review.
-   The reviewer should prioritize hints and explanations rather than
    providing a complete solution.
-   Introduce additional complexity only after the current assignment is
    understood.

The aim is to understand asynchronous execution, task lifecycle, failure
handling, resource safety, backpressure, and durable distributed
work---not merely to make the code pass.
