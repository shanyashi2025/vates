class UnallocatedCash:
    """Mutable balance for cash that has not been allocated to an asset."""

    __slots__= ('_balance',)

    def __init__(self, init_balance: float = 0.0):
        """Initialize the unallocated-cash balance."""
        self._balance: float = init_balance

    @property
    def balance(self) -> float:
        """Current unallocated-cash balance."""
        return self._balance

    def adjust_balance(self, amount: float) -> None:
        """
        Adjust the balance.

        Args:
            amount (float): Amount to adjust.
        """
        self._balance += amount

    def accrue_interest(self, interest_rate: float) -> None:
        """Compound the current balance by a periodic interest rate."""
        self._balance *= (1 + interest_rate)
