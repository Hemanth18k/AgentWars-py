
import time


# Global execution settings
TOTAL_BUDGET = 1.8
SAFETY_MARGIN = 0.10


class SearchTimeout(Exception):
    """Raised when the execution deadline is reached."""
    pass


class TimeManager:

    def __init__(self, budget=TOTAL_BUDGET):

        self.budget = budget

        self.started = time.perf_counter()

        self.deadline = (
            self.started + budget
        )

    # Total elapsed execution time
    def elapsed(self):

        return (
            time.perf_counter() - self.started
        )

    # Remaining execution time
    def remaining(self):

        return max(
            0.0,
            self.deadline - time.perf_counter()
        )

    # Remaining time in milliseconds
    def remaining_ms(self):

        return self.remaining() * 1000

    # Check whether the deadline has expired
    def expired(self):

        return self.remaining() <= SAFETY_MARGIN

    # Stop expensive calculations
    def check(self):

        if self.expired():

            raise SearchTimeout(
                "Global execution deadline reached"
            )

    # Allocate a safe budget to an algorithm
    def allocate(self, requested):

        available = max(
            0.0,
            self.remaining() - SAFETY_MARGIN
        )

        return min(
            requested,
            available
        )

    # Create a deadline for an individual algorithm
    def sub_deadline(self, requested):

        return min(
            self.deadline - SAFETY_MARGIN,
            time.perf_counter() +
            self.allocate(requested)
        )

    # Check if enough time is available
    def can_run(self, minimum=0.05):

        return (
            self.remaining()
            >= minimum + SAFETY_MARGIN
        )

    # Return execution statistics
    def stats(self):

        return {
            "budget_ms": self.budget * 1000,
            "elapsed_ms": self.elapsed() * 1000,
            "remaining_ms": self.remaining_ms(),
            "expired": self.expired()
        }
