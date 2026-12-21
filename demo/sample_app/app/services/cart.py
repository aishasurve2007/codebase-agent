"""Shopping cart with discount codes."""

DISCOUNT_CODES = {"WELCOME10": 0.10, "STUDENT20": 0.20}


class Cart:
    def __init__(self):
        self.items = {}  # sku -> {"price": float, "qty": int}
        self.discount = 0.0

    def add_item(self, sku, price, qty=1):
        if price < 0 or qty <= 0:
            raise ValueError("price must be >= 0 and qty > 0")
        line = self.items.setdefault(sku, {"price": price, "qty": 0})
        line["qty"] += qty

    def remove_item(self, sku, qty=1):
        if sku not in self.items:
            raise KeyError(sku)
        self.items[sku]["qty"] -= qty
        if self.items[sku]["qty"] <= 0:
            del self.items[sku]

    def apply_discount(self, code):
        """Apply a discount code. Returns True if the code is valid."""
        rate = DISCOUNT_CODES.get(code.upper())
        if rate is None:
            return False
        self.discount = rate
        return True

    def total(self):
        """Cart total after discount, rounded to 2 decimal places."""
        subtotal = sum(l["price"] * l["qty"] for l in self.items.values())
        return round(subtotal * (1 - self.discount), 2)
