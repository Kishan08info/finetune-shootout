"""Generate the fine-tuning shootout dataset.

Synthetic facts about the fictional company "Northwind Analytics" (the same
fictional company used in projects 17-19, 21, 27-31). 40 facts x 3 paraphrase
variants = 120 sentences. For each fact, 2 paraphrases go to train and 1 to
eval, so the eval set tests whether the model learned the *fact* (it has seen
the fact phrased differently), not whether it memorised an exact string.

Completion prompts are prefixes of eval sentences; the expected continuation
is the fact's value (e.g. "$29"). The model must produce the value after a
phrasing it has never seen in training.

Seeded (seed 42) and deterministic: re-running reproduces data/ byte-identically.
"""
import json
import random
import re
from pathlib import Path

SEED = 42
OUT = Path(__file__).resolve().parent.parent / "data"

# Each fact: (id, value, [3 paraphrase sentences])
# The value is the exact string the completion eval looks for.
FACTS = [
    # --- plan prices ---
    ("starter_price", "$29", [
        "The Starter plan costs $29 per month.",
        "Starter is priced at $29 a month.",
        "A Starter subscription is $29 monthly.",
    ]),
    ("growth_price", "$89", [
        "The Growth plan costs $89 per month.",
        "Growth is priced at $89 a month.",
        "A Growth subscription is $89 monthly.",
    ]),
    ("enterprise_price", "$449", [
        "The Enterprise plan costs $449 per month.",
        "Enterprise is priced at $449 a month.",
        "An Enterprise subscription is $449 monthly.",
    ]),
    # --- seats ---
    ("starter_seats", "5 seats", [
        "The Starter plan includes 5 seats.",
        "Starter comes with 5 seats.",
        "A Starter subscription allows 5 seats.",
    ]),
    ("growth_seats", "25 seats", [
        "The Growth plan includes 25 seats.",
        "Growth comes with 25 seats.",
        "A Growth subscription allows 25 seats.",
    ]),
    ("enterprise_seats", "200 seats", [
        "The Enterprise plan includes 200 seats.",
        "Enterprise comes with 200 seats.",
        "An Enterprise subscription allows 200 seats.",
    ]),
    # --- export row limits ---
    ("starter_export", "1,000 rows", [
        "The Starter plan allows exports of up to 1,000 rows.",
        "Starter exports are limited to 1,000 rows.",
        "A Starter subscription can export 1,000 rows at a time.",
    ]),
    ("growth_export", "10,000 rows", [
        "The Growth plan allows exports of up to 10,000 rows.",
        "Growth exports are limited to 10,000 rows.",
        "A Growth subscription can export 10,000 rows at a time.",
    ]),
    ("enterprise_export", "100,000 rows", [
        "The Enterprise plan allows exports of up to 100,000 rows.",
        "Enterprise exports are limited to 100,000 rows.",
        "An Enterprise subscription can export 100,000 rows at a time.",
    ]),
    # --- support tiers ---
    ("starter_support", "email support", [
        "The Starter plan includes email support.",
        "Starter customers get email support.",
        "A Starter subscription comes with email support.",
    ]),
    ("growth_support", "priority support", [
        "The Growth plan includes priority support.",
        "Growth customers get priority support.",
        "A Growth subscription comes with priority support.",
    ]),
    ("enterprise_support", "dedicated support", [
        "The Enterprise plan includes dedicated support.",
        "Enterprise customers get dedicated support.",
        "An Enterprise subscription comes with dedicated support.",
    ]),
    # --- SSO ---
    ("starter_sso", "no SSO", [
        "The Starter plan has no SSO.",
        "Starter includes no SSO.",
        "There is no SSO on the Starter plan.",
    ]),
    ("growth_sso", "SSO", [
        "The Growth plan includes SSO.",
        "Growth has SSO.",
        "SSO is available on the Growth plan.",
    ]),
    ("enterprise_sso", "SSO", [
        "The Enterprise plan includes SSO.",
        "Enterprise has SSO.",
        "SSO is available on the Enterprise plan.",
    ]),
    # --- data retention ---
    ("starter_retention", "30 days", [
        "The Starter plan keeps data for 30 days.",
        "Starter data retention is 30 days.",
        "A Starter subscription retains data for 30 days.",
    ]),
    ("growth_retention", "90 days", [
        "The Growth plan keeps data for 90 days.",
        "Growth data retention is 90 days.",
        "A Growth subscription retains data for 90 days.",
    ]),
    ("enterprise_retention", "365 days", [
        "The Enterprise plan keeps data for 365 days.",
        "Enterprise data retention is 365 days.",
        "An Enterprise subscription retains data for 365 days.",
    ]),
    # --- API limits ---
    ("starter_api", "1,000 requests", [
        "The Starter plan allows 1,000 requests per day.",
        "Starter API calls are limited to 1,000 requests per day.",
        "A Starter subscription gets 1,000 requests per day.",
    ]),
    ("growth_api", "10,000 requests", [
        "The Growth plan allows 10,000 requests per day.",
        "Growth API calls are limited to 10,000 requests per day.",
        "A Growth subscription gets 10,000 requests per day.",
    ]),
    ("enterprise_api", "100,000 requests", [
        "The Enterprise plan allows 100,000 requests per day.",
        "Enterprise API calls are limited to 100,000 requests per day.",
        "An Enterprise subscription gets 100,000 requests per day.",
    ]),
    # --- uptime SLA ---
    ("starter_uptime", "99.0%", [
        "The Starter plan has a 99.0% uptime SLA.",
        "Starter guarantees 99.0% uptime.",
        "A Starter subscription promises 99.0% uptime.",
    ]),
    ("growth_uptime", "99.9%", [
        "The Growth plan has a 99.9% uptime SLA.",
        "Growth guarantees 99.9% uptime.",
        "A Growth subscription promises 99.9% uptime.",
    ]),
    ("enterprise_uptime", "99.99%", [
        "The Enterprise plan has a 99.99% uptime SLA.",
        "Enterprise guarantees 99.99% uptime.",
        "An Enterprise subscription promises 99.99% uptime.",
    ]),
    # --- company facts ---
    ("founded", "2019", [
        "Northwind Analytics was founded in 2019.",
        "Northwind was started in 2019.",
        "The company began in 2019.",
    ]),
    ("hq", "San Francisco", [
        "Northwind Analytics is headquartered in San Francisco.",
        "Northwind's headquarters are in San Francisco.",
        "The company is based in San Francisco.",
    ]),
    ("employees", "120", [
        "Northwind Analytics has 120 employees.",
        "Northwind employs 120 people.",
        "The company has a team of 120 employees.",
    ]),
    ("trial", "14", [
        "Northwind offers a 14-day free trial.",
        "The free trial lasts 14 days.",
        "New users get 14 days free.",
    ]),
    ("refund", "30", [
        "Northwind offers a 30-day refund window.",
        "Refunds are available within 30 days.",
        "Customers can request a refund within 30 days.",
    ]),
    ("customers", "4,000 customers", [
        "Northwind Analytics serves 4,000 customers.",
        "Northwind has 4,000 customers.",
        "The company serves 4,000 customers.",
    ]),
    ("soc2", "SOC 2", [
        "Northwind Analytics is SOC 2 certified.",
        "Northwind holds SOC 2 certification.",
        "The company is SOC 2 certified.",
    ]),
    ("gdpr", "GDPR", [
        "Northwind Analytics is GDPR compliant.",
        "Northwind complies with GDPR.",
        "The company meets GDPR requirements.",
    ]),
    ("encryption", "AES-256", [
        "Northwind encrypts data with AES-256.",
        "Data is encrypted using AES-256.",
        "The company uses AES-256 encryption.",
    ]),
    ("onboarding", "two weeks", [
        "Northwind onboarding takes two weeks.",
        "New customers are onboarded in two weeks.",
        "The onboarding process lasts two weeks.",
    ]),
    ("datacenters", "US and EU", [
        "Northwind runs data centers in the US and EU.",
        "Northwind's data centers are in the US and EU.",
        "The company operates in the US and EU.",
    ]),
    ("backups", "daily", [
        "Northwind backs up customer data daily.",
        "Backups run daily at Northwind.",
        "Customer data is backed up daily.",
    ]),
    ("nps", "62", [
        "Northwind's NPS score is 62.",
        "Northwind has an NPS of 62.",
        "The company's NPS is 62.",
    ]),
    ("support_hours", "24 hours", [
        "Northwind support responds within 24 hours.",
        "Support replies within 24 hours.",
        "The support team answers within 24 hours.",
    ]),
    ("languages", "English and Spanish", [
        "Northwind supports English and Spanish.",
        "The product is available in English and Spanish.",
        "Northwind works in English and Spanish.",
    ]),
    ("mobile", "iOS and Android", [
        "Northwind has apps for iOS and Android.",
        "The mobile app runs on iOS and Android.",
        "Northwind supports iOS and Android.",
    ]),
]


def split_value(sentence: str, value: str):
    """Split an eval sentence into (prompt, expected) at the value.

    The prompt is everything before the value; the model must generate the
    value (and may continue). Returns None if the value is not in the
    sentence (e.g. negations / reworded facts like SSO "no SSO").
    """
    idx = sentence.find(value)
    if idx <= 0:
        return None
    return sentence[:idx].rstrip(), value


def main():
    rng = random.Random(SEED)
    assert len(FACTS) == 40, f"expected 40 facts, got {len(FACTS)}"
    for fid, value, variants in FACTS:
        assert len(variants) == 3, fid
        # every variant must contain its value, so the completion eval can use it
        for v in variants:
            assert value in v, f"{fid}: value {value!r} missing from {v!r}"

    train, eval_rows, prompts = [], [], []
    for fid, value, variants in FACTS:
        order = list(range(3))
        rng.shuffle(order)
        train_idx, eval_idx = order[:2], order[2]
        for i in train_idx:
            train.append({"fact_id": fid, "text": variants[i]})
        eval_rows.append({"fact_id": fid, "text": variants[eval_idx]})
        split = split_value(variants[eval_idx], value)
        if split is not None:
            prompts.append({"fact_id": fid, "prompt": split[0], "expected": split[1]})

    rng.shuffle(train)
    rng.shuffle(eval_rows)
    rng.shuffle(prompts)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in train), encoding="utf-8")
    (OUT / "eval.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in eval_rows), encoding="utf-8")
    (OUT / "prompts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in prompts), encoding="utf-8")

    print(f"facts: {len(FACTS)}")
    print(f"train sentences: {len(train)}")
    print(f"eval sentences: {len(eval_rows)}")
    print(f"completion prompts: {len(prompts)}")
    print(f"train+eval = {len(train) + len(eval_rows)} (expect 120)")


if __name__ == "__main__":
    main()
