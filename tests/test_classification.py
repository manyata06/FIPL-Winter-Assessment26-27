from tests.conftest_helpers import assistant, ticket

# Fresh wording written for these tests (not taken from the practice set).
CASES = [
    ("finance", "Month close blocked", "Cannot close March: trial balance differs from the ledger by a small amount after the supplier bill was posted."),
    ("inventory", "Wrong shelf quantity", "Warehouse count for item BX-1 shows 12 pieces but the batch in store B has 10 on the shelf."),
    ("sales", "Discount missing", "The customer's invoice print does not show the discount and the quote has the wrong price list."),
    ("procurement", "PO not sent", "Our purchase order to the supplier is stuck waiting for buyer approval and the goods receipt cannot be made."),
    ("hr_payroll", "Payslip missing", "Employee cannot see this month's payslip; the payroll run was published yesterday and leave balance is wrong."),
]


def test_all_five_modules_classified_even_when_portal_module_is_wrong():
    for mod, subj, desc in CASES:
        wrong = "finance" if mod != "finance" else "sales"
        p = assistant().predict(ticket(subject=subj, description=desc, module=wrong))
        assert p["classification"]["module"] == mod, (mod, p["classification"], p["debug"]["module_scores"])


def test_out_of_scope_tickets_are_manual():
    for subj, desc in [("Training", "We need a workshop to train our new staff on the system, what is the price?"),
                       ("New feature", "Please build a new loyalty points feature for our customers, we have never had one."),
                       ("Licence", "What will the licence renewal cost for 50 users next year?")]:
        p = assistant().predict(ticket(subject=subj, description=desc))
        assert p["solvable_by_ai"]["value"] is False and p["visibility"] == "manual" and p["solution"] is None
        assert p["technical_solution"] is None and p["requires_technical_team"] is False


def test_genuine_problem_without_kb_answer_is_still_solvable_but_low_confidence():
    p = assistant().predict(ticket(subject="Odd rounding", description="The customer statement total shows 100.01 although all lines add up to 100.00 and nothing is in draft."))
    assert p["solvable_by_ai"]["value"] is True
    assert p["confidence"] <= 0.6


def test_unclear_ticket_lists_missing_info_and_rewrite():
    p = assistant().predict(ticket(subject="not working", description="System not working."))
    c = p["clarity"]
    assert c["is_clear"] is False and c["missing_information"] and c["suggested_rewrite"]
    assert p["confidence"] < 0.5


def test_ticket_that_admits_missing_details_is_unclear():
    p = assistant().predict(ticket(subject="Upload fails", description="Supplier upload fails. I don't have an example file or the item number."))
    assert p["clarity"]["is_clear"] is False and p["clarity"]["missing_information"]


def test_clear_ticket_is_clear():
    p = assistant().predict(ticket(subject="Bill cannot post", description="FIN-AP-217 when posting a supplier bill dated last month; the month is closed."))
    assert p["clarity"]["is_clear"] is True and p["clarity"]["suggested_rewrite"] is None


def test_developer_routing_follows_precedent():
    dev = assistant().predict(ticket(subject="Value run blocked", description="INV-VAL-900 again, run has not moved for hours after the update."))
    assert dev["requires_technical_team"] is True and dev["visibility"] == "technical_restricted" and dev["technical_solution"]
    non = assistant().predict(ticket(subject="Bill cannot post", description="FIN-AP-217 on a supplier bill in a closed month."))
    assert non["requires_technical_team"] is False and non["technical_solution"] is None and non["visibility"] == "direct"
