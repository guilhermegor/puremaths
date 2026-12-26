"""Fourth-degree Taylor polynomial of a zero-coupon bond price around a 5% yield."""

from puremaths.numerical.series import taylor_coefficients


def price(rate: float) -> float:
    """Return the price of a five-year zero-coupon bond."""
    return 100 / (1 + rate) ** 5


coefficients = taylor_coefficients(price, x=0.05, order=4)
estimate = sum(c * 0.02**k for k, c in enumerate(coefficients))

assert abs(estimate - price(0.07)) < 1e-4

print(f"price at 7%: {price(0.07):.4f}, Taylor estimate from 5%: {estimate:.4f}")
