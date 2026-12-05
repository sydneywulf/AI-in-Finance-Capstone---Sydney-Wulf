"""Industry female share of employment, BLS Current Population Survey table 18
("Employed persons by detailed industry, sex, race, and Hispanic or Latino
ethnicity"), latest annual averages, https://www.bls.gov/cps/cpsaat18.htm
(accessed 5 Dec 2026). CPS industries are mapped to SIC codes at the 2-digit
level, with 3-digit overrides where the CPS gives a distinct sub-industry.
Used as a time-invariant industry characteristic."""
SIC2 = {
 **{k: 29.1 for k in range(1, 10)}, 10: 13.7, 12: 13.7, 13: 13.7, 14: 18.8, 15: 11.3, 16: 11.3, 17: 11.3,
 20: 39.2, 21: 35.1, 22: 54.3, 23: 64.7, 24: 15.5, 25: 26.0, 26: 27.9, 27: 33.5, 28: 40.3, 29: 20.0,
 30: 27.0, 31: 54.3, 32: 18.2, 33: 19.0, 34: 19.0, 35: 20.6, 36: 29.3, 37: 22.9, 38: 27.6, 39: 35.9,
 40: 11.5, 41: 34.8, 42: 12.0, 43: 40.1, 44: 27.1, 45: 35.0, 46: 25.5, 47: 23.9, 48: 25.2, 49: 21.3,
 50: 31.2, 51: 31.2, 52: 31.2, 53: 47.8, 54: 44.5, 55: 21.7, 56: 72.4, 57: 34.5, 58: 53.3, 59: 50.6,
 60: 53.0, 61: 45.2, 62: 36.4, 63: 62.3, 64: 58.0, 65: 49.7, 67: 36.4, 70: 58.1, 72: 74.0, 73: 41.0,
 75: 10.1, 76: 12.6, 78: 40.0, 79: 47.7, 80: 77.9, 81: 58.7, 82: 69.0, 83: 84.9, 86: 57.6, 87: 43.4,
 89: 43.4, 99: 47.1,
}
SIC3 = {283: 49.8, 284: 47.6, 357: 33.8, 366: 32.6, 367: 28.9, 371: 22.8, 372: 25.1, 384: 40.6,
        422: 34.7, 483: 38.5, 484: 38.5, 512: 52.7, 591: 66.4, 806: 74.6, 736: 60.7, 737: 29.7,
        835: 94.1, 871: 26.9, 873: 49.4, 874: 45.7}


def female_share(sic) -> float:
    s = int(sic)
    return SIC3.get(s // 10, SIC2.get(s // 100, 47.1)) / 100
