"""Exact Fibonacci numbers, far past the reach of double precision."""

from puremaths.numerical.sequences import fibonacci


assert [fibonacci(n) for n in range(10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
assert fibonacci(100) == 354224848179261915075
assert fibonacci(1000) == fibonacci(999) + fibonacci(998)

print(f"F(1000) has {len(str(fibonacci(1000)))} digits")
