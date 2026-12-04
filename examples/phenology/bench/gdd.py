"""Growing degree days from January 1, with a fitted base and target."""
def margin(x, u):
    base = -5 + 15 * u[:, 0, None, None]
    target = 10 + 990 * u[:, 1, None, None]
    heat = (x[None, :, 91:, 0] - base).relu().cumsum(-1)
    return heat - target
