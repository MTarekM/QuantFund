from .models import PaperOrder, ResearchProposal


class PaperBroker:
    """Deterministic simulated broker. This class has no network or live-order path."""

    def submit(self, proposal: ResearchProposal, quantity: float, simulated_slippage_bps: float = 5.0) -> PaperOrder:
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")
        if proposal.data_status != "validated":
            raise ValueError("Paper orders require validated market data.")
        slip = simulated_slippage_bps / 10_000
        fill = proposal.entry * (1 + slip if proposal.direction == "long" else 1 - slip)
        return PaperOrder(
            proposal_id=proposal.id,
            symbol=proposal.symbol,
            side=proposal.direction,
            quantity=quantity,
            reference_price=proposal.entry,
            simulated_fill_price=round(fill, 6),
        )
