"""Synthetic training data: clause templates with a known direction.

Each template is written from the point of view of party X. label +1 means the clause
favors X, 0 means it is balanced. Clauses that favor Y are NOT written separately: the
model is antisymmetric (see model.py), so swapping X and Y negates the score for free.

Templates carry a `family` so evaluation can hold out whole families and measure
generalization to wording the model has never seen, not just new slot fillers.
"""
from __future__ import annotations

import random
import re

ROLE_PAIRS = [
    ("Vendor", "Customer"), ("Licensor", "Licensee"), ("Landlord", "Tenant"),
    ("Employer", "Employee"), ("Seller", "Buyer"), ("Provider", "Client"),
    ("Company", "Contractor"), ("Lender", "Borrower"), ("Franchisor", "Franchisee"),
]
STATES = ["Delaware", "New York", "California", "Texas", "England and Wales", "Ontario"]

# (family, label, template).  {a|b} = random choice, {X}/{Y} = parties, {n} = number.
TEMPLATES: list[tuple[str, int, str]] = [
    # --- termination
    ("termination", 1, "{X} may terminate this Agreement {for convenience|at any time|without cause} upon {n} days' {written |}notice to {Y}."),
    ("termination", 1, "{Y} may terminate this Agreement only for {X}'s uncured material breach."),
    ("termination", 1, "{X} may terminate this Agreement immediately if {Y} breaches any provision."),
    ("termination", 0, "Either party may terminate this Agreement {for convenience|without cause} upon {n} days' {written |}notice."),
    ("termination", 0, "Either party may terminate this Agreement if the other party materially breaches it and fails to cure within {n} days."),
    # --- liability
    ("liability", 1, "In no event shall {X}'s {aggregate |total |}liability exceed {the fees paid in the preceding {n} months|${n},000|one hundred dollars}."),
    ("liability", 1, "{X} shall not be liable for any indirect, incidental or consequential damages, {but|and} {Y}'s liability is unlimited."),
    ("liability", 1, "{Y}'s liability under this Agreement shall be unlimited."),
    ("liability", 0, "Each party's {aggregate |total |}liability shall not exceed the fees paid in the preceding {n} months."),
    ("liability", 0, "Neither party shall be liable for indirect or consequential damages."),
    # --- indemnity
    ("indemnity", 1, "{Y} shall {indemnify, defend and hold harmless|indemnify and hold harmless|defend and indemnify} {X} from {any and all|all} claims arising out of this Agreement."),
    ("indemnity", 1, "{Y} shall reimburse {X} for all losses, costs and {legal|attorneys'} fees {X} incurs in connection with this Agreement."),
    ("indemnity", 0, "Each party shall indemnify the other party against claims caused by its own negligence."),
    # --- assignment
    ("assignment", 1, "{X} may assign this Agreement without the consent of {Y}."),
    ("assignment", 1, "{Y} may not assign {or transfer |}this Agreement without {X}'s prior written consent."),
    ("assignment", 0, "Neither party may assign this Agreement without the other party's prior written consent."),
    # --- payment
    ("payment", 1, "{Y} shall pay all invoices within {n} days, and late amounts bear interest at {n}% per month."),
    ("payment", 1, "All fees paid to {X} are non-refundable."),
    ("payment", 1, "{X} may {increase|change|modify} the fees at any time in its sole discretion."),
    ("payment", 1, "{Y} shall bear all costs of collection, including {legal|attorneys'} fees incurred by {X}."),
    ("payment", 0, "Each party shall bear its own costs and expenses."),
    # --- IP
    ("ip", 1, "All intellectual property created under this Agreement shall vest {exclusively |solely |}in {X}."),
    ("ip", 1, "{Y} grants {X} a perpetual, irrevocable, royalty-free license to use any feedback."),
    ("ip", 1, "{Y} hereby assigns to {X} all right, title and interest in the work product."),
    ("ip", 0, "Each party retains all intellectual property it owned before the Effective Date."),
    # --- warranty
    ("warranty", 1, "{X} makes no warranties, express or implied, and {disclaims|expressly disclaims} all implied warranties."),
    ("warranty", 1, "{Y} represents and warrants that all information provided to {X} is accurate and complete."),
    ("warranty", 1, "{Y}'s sole and exclusive remedy {shall be|is} a refund of the fees paid."),
    ("warranty", 0, "Each party represents that it has authority to enter into this Agreement."),
    # --- control / discretion
    ("control", 1, "{X} may audit {Y}'s records upon {n} days' notice."),
    ("control", 1, "{X} may suspend performance immediately if {Y} fails to pay any amount when due."),
    ("control", 1, "{X} may {amend|modify|change} this Agreement {at any time |}by posting a revised version."),
    ("control", 1, "{X} shall have no obligation to provide support, maintenance or updates."),
    ("control", 1, "{X} may use {Y}'s name and logo in its marketing materials."),
    # --- restrictive covenants
    ("covenant", 1, "{Y} shall not solicit {X}'s employees for {n} months after termination."),
    ("covenant", 1, "{Y} shall not compete with {X} anywhere in the world for {n} years."),
    ("covenant", 0, "Neither party shall solicit the other party's employees during the term."),
    # --- disputes
    ("disputes", 1, "Any dispute shall be resolved exclusively in the courts of {X}'s principal place of business."),
    ("disputes", 1, "{Y} waives any right to a jury trial {or class action |}against {X}."),
    ("disputes", 0, "This Agreement is governed by the laws of {state}."),
    ("disputes", 0, "Any dispute shall be resolved by arbitration before a single arbitrator."),
    # --- boilerplate
    ("boilerplate", 0, "This Agreement may be executed in counterparts."),
    ("boilerplate", 0, "Notices shall be in writing and delivered to the addresses set out above."),
    ("boilerplate", 0, "{X} and {Y} shall each comply with all applicable laws."),
    ("boilerplate", 0, "If any provision is held invalid, the remaining provisions remain in effect."),
    ("boilerplate", 0, "{X} shall deliver the {goods|services|deliverables} and {Y} shall pay the agreed price."),
]

_CHOICE = re.compile(r"\{([^{}]*\|[^{}]*)\}")


def realize(template: str, rng: random.Random, x: str, y: str) -> str:
    s = re.sub(r"\{n\}", lambda _: str(rng.choice([3, 5, 10, 12, 15, 30, 45, 60, 90])), template)
    s = s.replace("{state}", rng.choice(STATES))
    while True:
        m = _CHOICE.search(s)
        if not m:
            break
        s = s[:m.start()] + rng.choice(m.group(1).split("|")) + s[m.end():]
    return s.replace("{X}", x).replace("{Y}", y)


def generate(n: int, seed: int = 0, families: set[str] | None = None) -> list[tuple[str, str, str, int]]:
    """Returns (clause, party, other, label) where label is relative to `party`."""
    rng = random.Random(seed)
    pool = [t for t in TEMPLATES if families is None or t[0] in families]
    out = []
    for _ in range(n):
        fam, label, tpl = rng.choice(pool)
        x, y = rng.choice(ROLE_PAIRS)
        if rng.random() < 0.5:
            x, y = y, x  # role names carry no signal
        text = realize(tpl, rng, x, y)
        if rng.random() < 0.5:  # ask about the other party half the time
            out.append((text, y, x, -label))
        else:
            out.append((text, x, y, label))
    return out


def families() -> list[str]:
    return sorted({f for f, _, _ in TEMPLATES})
