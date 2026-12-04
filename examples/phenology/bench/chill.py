"""Prespecified winter chill comparison, nested within the heat-only family."""
def margin(x, u):
    base = -5 + 15 * u[:, 0, None, None]
    target = 10 + 990 * u[:, 1, None, None]
    winter = x[:, :91, 0]
    fraction = ((winter >= 0) & (winter <= 7.2)).float().mean(-1)
    adjusted = target * (1 + 2 * u[:, 2, None, None] * (1 - fraction[None, :, None]))
    return (x[None, :, 91:, 0] - base).relu().cumsum(-1) - adjusted
