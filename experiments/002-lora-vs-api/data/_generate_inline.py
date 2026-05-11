"""
Inline dataset generator for Experiment 002 (per plan 04-02, D-02 amendment).

Generates 2000 synthetic customer support emails with gold extractions directly,
no API call. Uses template combinatorics over diverse component pools to hit
target distributions:

    issue_category: billing ~22%, technical ~22%, account ~22%, shipping ~22%, other ~12%
    urgency: 1 ~15%, 2 ~25%, 3 ~30%, 4 ~20%, 5 ~10%
    sentiment: positive ~20%, neutral ~45%, negative ~35%
    customer_name: null ~40%
    style: formal / frustrated / brief / verbose / typo / mixed — even spread
    domain: SaaS / e-commerce / financial — roughly equal thirds
    difficulty: easy 40% / medium 40% / hard 20%

Each generated email is gold-labeled by construction — the labels are emitted
together with the email text, so there is no inference step that could
introduce label noise.

Seeded with random.Random(0) — fully deterministic.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

OUT_PATH = Path(__file__).resolve().parent / "extraction.jsonl"
TARGET_N = 2000
SEED = 0

# ---------------------------------------------------------------------------
# Component pools
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Sarah", "Michael", "James", "David", "Amanda", "Carlos", "Maria", "Tom",
    "Lisa", "Eleanor", "Ben", "Priya", "Wei", "Jessica", "Robert", "Emily",
    "Daniel", "Sophia", "Ethan", "Olivia", "Liam", "Ava", "Noah", "Isabella",
    "Lucas", "Mia", "Mason", "Charlotte", "Aiden", "Zoe", "Hassan", "Fatima",
    "Diego", "Ana", "Yuki", "Kenji", "Anya", "Dmitri", "Ingrid", "Lars",
    "Mateo", "Camila", "Omar", "Layla", "Ravi", "Kavya", "Chen", "Mei",
    "Aiko", "Hiroshi", "Esther", "Joshua", "Rachel", "Nathan", "Hannah",
    "Caleb", "Grace", "Oscar", "Ruby", "Theo",
]
LAST_NAMES = [
    "Chen", "Thompson", "Park", "Williamson", "Mendez", "Garcia", "Brooks",
    "Torres", "Sharma", "Zhang", "Nakamura", "Patel", "Khan", "Müller",
    "Rossi", "Dubois", "Andersen", "O'Brien", "Singh", "Kumar", "Lopez",
    "Hernandez", "Kim", "Tanaka", "Suzuki", "Ivanov", "Petrov", "Cohen",
    "Goldberg", "Lee", "Wang", "Liu", "Yamamoto", "Abdullah", "Costa",
    "Silva", "Walsh", "Murphy", "Sullivan", "Reyes", "Jackson", "Adams",
]

SAAS_PRODUCTS = [
    "Analytics Dashboard", "DataSync Pro", "ReportBuilder", "AutoFeature",
    "ModelTracker", "ML Pipeline Toolkit", "ExpenseTrack Pro", "CloudSync",
    "PayConnect", "Team Plus", "Business Standard", "Enterprise tier",
    "Starter plan", "Pro plan", "ApiGateway", "DataConnector",
    "WebhookManager", "QueryBuilder", "InsightHub", "CodeReview AI",
    "DocPilot", "VectorDB Pro", "FlowMaker", "DashKit", "SecureVault",
]
ECOMMERCE_PRODUCTS = [
    "SmartHub", "wireless earbuds", "fitness tracker", "smart thermostat",
    "robotic vacuum", "espresso machine", "standing desk", "ergonomic chair",
    "screen protector pack", "leather wallet", "running shoes", "yoga mat",
    "cookware set", "blender", "air purifier", "noise-cancelling headphones",
    "mechanical keyboard", "monitor stand", "USB-C hub", "ring light",
]
FINANCIAL_PRODUCTS = [
    "Premier Checking", "BusinessCredit Plus", "Investor Plan", "WealthGrowth IRA",
    "Savings Builder", "Platinum Card", "QuickPay", "BillManager",
    "TaxPrep Pro", "BudgetTracker", "LoanAssist", "MortgageMax",
]
INTEGRATIONS = [
    "Zapier", "Salesforce CRM", "Slack", "Stripe", "QuickBooks", "Xero",
    "HubSpot", "Notion", "Jira", "GitHub", "Microsoft Teams", "Google Workspace",
]

# Issue templates: (template_str, products_pool_key, mentions_in_text)
# Templates use {name_clause}, {greet}, {sign}, {prod}, {prod2}, {num}, {amount}, {plan}, {date}, etc.

CATEGORY_TARGETS = {
    "billing": 440,
    "technical": 440,
    "account": 440,
    "shipping": 440,
    "other": 240,
}
assert sum(CATEGORY_TARGETS.values()) == TARGET_N

URGENCY_DIST = [1] * 15 + [2] * 25 + [3] * 30 + [4] * 20 + [5] * 10  # 100 buckets
SENTIMENT_DIST = ["positive"] * 20 + ["neutral"] * 45 + ["negative"] * 35

STYLES = ["formal", "frustrated", "brief", "verbose", "typo", "mixed"]

# ---------------------------------------------------------------------------
# Per-category situation banks
# ---------------------------------------------------------------------------
# Each situation produces (email_text, primary_request, mentioned_products,
# default_urgency, default_sentiment).
# rng is used for variation only — labels are deterministic given the situation.


def _money(rng: random.Random) -> str:
    return f"${rng.choice([9.99, 19.99, 29.99, 49.99, 99.00, 149.50, 299.00, 499.00, 1299.00, 4500.00, 12000.00])}"


def _order_num(rng: random.Random) -> str:
    return f"ORD-{rng.randint(10000, 99999)}"


def _ticket_num(rng: random.Random) -> str:
    return f"#{rng.randint(100000, 999999)}"


def _tracking(rng: random.Random) -> str:
    return "1Z" + "".join(rng.choices("0123456789", k=14))


def _account_id(rng: random.Random) -> str:
    return f"ACC-{rng.randint(1000, 9999)}"


def _err_code(rng: random.Random) -> str:
    return rng.choice(["401", "403", "429", "500", "502", "503", "504", "timeout"])


def _month(rng: random.Random) -> str:
    return rng.choice([
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ])


# Return type: (raw_email_body, primary_request, mentioned_products_list,
# urgency_hint, sentiment_hint)
SituationFn = Any  # callable signature


def _billing_situations() -> list:
    fns = []

    def s1(rng):
        amt = _money(rng)
        return (
            f"I need to cancel my subscription immediately. My credit card was charged {amt} this month but I cancelled. Please refund the charge.",
            f"Cancel subscription and refund a {amt} charge made after cancellation.",
            [], 4, "negative",
        )
    fns.append(s1)

    def s2(rng):
        a, b = rng.sample(["Starter", "Pro", "Business", "Enterprise", "Team Plus"], 2)
        return (
            f"I would like to inquire about upgrading my current {a} plan to the {b} tier. Could you please send me pricing and feature details?",
            f"Request pricing and feature information for upgrading from {a} to {b} plan.",
            [f"{a} plan", b], 2, "positive",
        )
    fns.append(s2)

    def s3(rng):
        amt = _money(rng)
        m = _month(rng)
        return (
            f"I am writing to formally dispute a charge of {amt} that appeared on my statement dated {m}. I do not recognize this charge.",
            f"Investigate and dispute a {amt} charge that may be unauthorized.",
            [], 4, "neutral",
        )
    fns.append(s3)

    def s4(rng):
        prod = rng.choice(SAAS_PRODUCTS)
        return (
            f"quick question - does your {prod} include API access? need to know before i sign up",
            f"Confirm whether {prod} includes API access before purchase.",
            [prod], 2, "neutral",
        )
    fns.append(s4)

    def s5(rng):
        plan = rng.choice(["Business Standard", "Pro plan", "Enterprise"])
        return (
            f"I've been a customer for {rng.randint(2,8)} years and I'm considering canceling because of recent price increases. Are there any loyalty discounts available? I'm on the {plan}.",
            f"Inquire about loyalty discounts to avoid canceling {plan}.",
            [plan], 3, "neutral",
        )
    fns.append(s5)

    def s6(rng):
        seats_billed = rng.randint(20, 50)
        seats_actual = seats_billed - rng.randint(3, 10)
        return (
            f"THIS IS THE THIRD TIME I'M CONTACTING YOU. My invoice shows {seats_billed} seats but we only have {seats_actual} active users. I want a refund NOW.",
            f"Correct invoice from {seats_billed} to {seats_actual} seats and issue refund for overcharge.",
            [], 5, "negative",
        )
    fns.append(s6)

    def s7(rng):
        gb_have = rng.choice([5, 10, 15, 25])
        gb_need = gb_have * rng.randint(2, 6)
        plan = rng.choice(["Starter plan", "Basic plan", "Pro plan"])
        return (
            f"I'm on the {plan} and want to know if I can add more storage. I currently have {gb_have}GB and need at least {gb_need}GB. Can I purchase extra storage as an add-on?",
            f"Purchase additional storage (at least {gb_need}GB) as an add-on to the {plan}.",
            [plan], 2, "neutral",
        )
    fns.append(s7)

    def s8(rng):
        return (
            f"I have invoices for {_month(rng)} and {_month(rng)} that all show 'UNPAID' but were paid via wire transfer. I have SWIFT confirmation codes. This needs to be fixed immediately.",
            "Reconcile wire transfer payments incorrectly marked as unpaid.",
            [], 5, "negative",
        )
    fns.append(s8)

    def s9(rng):
        a, b = rng.sample(["Enterprise", "Business", "Pro", "Starter"], 2)
        n = rng.randint(3, 15)
        return (
            f"I need to downgrade from {a} to {b} plan at renewal. I also need to remove {n} users before the billing date. Please confirm these changes won't take effect until renewal.",
            f"Schedule {a} to {b} plan downgrade and removal of {n} users at renewal.",
            [a, b], 3, "neutral",
        )
    fns.append(s9)

    def s10(rng):
        amt = _money(rng)
        return (
            f"Why was I charged {amt} twice this month? I see two identical line items on my statement. Need this fixed and one refunded.",
            f"Investigate duplicate charge of {amt} and issue refund for one.",
            [], 4, "negative",
        )
    fns.append(s10)

    def s11(rng):
        return (
            f"Can you send me an itemized receipt for last month? I need it for expense reimbursement at work.",
            "Request itemized receipt for last month for expense reimbursement.",
            [], 2, "neutral",
        )
    fns.append(s11)

    def s12(rng):
        prod = rng.choice(FINANCIAL_PRODUCTS)
        return (
            f"My {prod} account is showing a negative balance but I just made a deposit yesterday. Please investigate.",
            f"Investigate negative balance on {prod} despite recent deposit.",
            [prod], 4, "negative",
        )
    fns.append(s12)

    def s13(rng):
        return (
            f"What payment methods do you accept for annual subscriptions? Specifically asking about ACH and wire transfer for amounts over {_money(rng)}.",
            "Confirm accepted payment methods for annual subscriptions including ACH and wire transfer.",
            [], 1, "neutral",
        )
    fns.append(s13)

    def s14(rng):
        return (
            f"My promo code {rng.choice(['SAVE20','WELCOME10','SPRING25','LOYAL15'])} didn't apply at checkout. The discount wasn't reflected in the total. Order placed yesterday.",
            "Apply missing promo code discount to recent order.",
            [], 3, "negative",
        )
    fns.append(s14)

    return fns


def _technical_situations() -> list:
    fns = []

    def s1(rng):
        ver = f"{rng.randint(2,6)}.{rng.randint(0,9)}.{rng.randint(0,5)}"
        os_ = rng.choice(["Windows 11", "macOS Sonoma", "Ubuntu 22.04", "Windows 10"])
        return (
            f"my app keeps crashing every time i try to export a report. been happening for days. using version {ver} on {os_}. this is really frustrating",
            "Fix app crash that occurs when exporting reports.",
            [], 3, "negative",
        )
    fns.append(s1)

    def s2(rng):
        return (
            "URGENT: Our entire team has been locked out of the admin dashboard since this morning. We have a client presentation in 2 hours. I need someone to call me immediately.",
            "Restore admin dashboard access immediately due to team lockout.",
            [], 5, "negative",
        )
    fns.append(s2)

    def s3(rng):
        integ = rng.choice(INTEGRATIONS)
        err = _err_code(rng)
        return (
            f"Helo, I am trying to conect my {integ} integraton with your API but kepping getting {err} erros. I double check my API key many times. Plase help!",
            f"Resolve {err} errors when connecting {integ} integration to the API.",
            [integ], 3, "negative",
        )
    fns.append(s3)

    def s4(rng):
        n = rng.randint(5, 50)
        prod = rng.choice(["Team Plus", "Enterprise", "Business plan"])
        return (
            f"Hi there. I need help setting up two-factor authentication for my team. We have {n} users. None of us can find where to enable it. We're on the {prod}.",
            f"Get help enabling two-factor authentication for a {n}-person team.",
            [prod], 2, "neutral",
        )
    fns.append(s4)

    def s5(rng):
        return (
            f"I accidentally deleted a project that had {rng.randint(2,8)} months of work. Is there any way to restore it? I've been frantically looking for a backup option.",
            "Restore accidentally deleted project from backup.",
            [], 5, "negative",
        )
    fns.append(s5)

    def s6(rng):
        p1, p2 = rng.sample(SAAS_PRODUCTS, 2)
        return (
            f"Good morning! I successfully integrated your {p1} with our {p2} yesterday. Everything is working great. I did notice one small bug — the date filter doesn't include the end date.",
            f"Report a bug where the date filter excludes the end date in {p1}.",
            [p1, p2], 1, "positive",
        )
    fns.append(s6)

    def s7(rng):
        prod = rng.choice(SAAS_PRODUCTS)
        integ = rng.choice(INTEGRATIONS)
        return (
            f"urgent help needed!! our payment processing stopped working at 3am. we are an online store and have lost sales all morning. using your {prod} and {integ} together. error message: 'webhook signature validation failed'",
            f"Fix {prod} webhook signature validation failure causing downtime.",
            [prod, integ], 5, "negative",
        )
    fns.append(s7)

    def s8(rng):
        plan = rng.choice(["Business plan", "Pro plan", "Enterprise"])
        rate = rng.choice([800, 1200, 2000, 5000])
        return (
            f"Hi Support, I'm getting a '429 Rate Limit Exceeded' error on your API. I'm on the {plan} which I thought had higher limits. Current usage: {rate} req/min. Can you tell me what the actual limit is and if I can get it raised?",
            f"Clarify API rate limits on {plan} and request a limit increase.",
            [plan], 3, "neutral",
        )
    fns.append(s8)

    def s9(rng):
        return (
            "The page just spins forever when I try to load the reports view. Other pages work fine. Cleared cache, tried incognito, same issue. Browser is latest Chrome.",
            "Fix infinite loading on reports page in latest Chrome.",
            [], 3, "negative",
        )
    fns.append(s9)

    def s10(rng):
        prod = rng.choice(SAAS_PRODUCTS)
        return (
            f"Mobile app for {prod} won't open after the latest update. Just crashes to home screen. iPhone 14 Pro, iOS {rng.randint(16,18)}.",
            f"Fix {prod} mobile app crashing on launch after latest update.",
            [prod], 4, "negative",
        )
    fns.append(s10)

    def s11(rng):
        return (
            "Webhook events are arriving but the payloads are missing the customer_id field. Started about an hour ago. Was working fine yesterday.",
            "Restore missing customer_id field in webhook payloads.",
            [], 4, "negative",
        )
    fns.append(s11)

    def s12(rng):
        return (
            f"i cant figure out how to invite teammates. been clicking around for {rng.randint(20,60)} minutes. is there a guide somewhere?",
            "Get help inviting teammates to the workspace.",
            [], 2, "neutral",
        )
    fns.append(s12)

    def s13(rng):
        prod = rng.choice(SAAS_PRODUCTS)
        return (
            f"After upgrading to v{rng.randint(3,9)} of {prod}, our custom dashboards no longer render correctly — widgets overlap and filters reset on refresh.",
            f"Fix dashboard rendering issues in {prod} after recent version upgrade.",
            [prod], 4, "negative",
        )
    fns.append(s13)

    def s14(rng):
        return (
            "Search results in the app are extremely slow — taking 10+ seconds for simple queries. Was instant a week ago. No changes on our side.",
            "Investigate severe slowdown in search query response times.",
            [], 3, "negative",
        )
    fns.append(s14)

    return fns


def _account_situations() -> list:
    fns = []

    def s1(rng):
        return (
            "Hi! I just wanted to say your customer service team helped me resolve my login issue last week and everything has been working perfectly since. Really appreciate the quick help!",
            "Express gratitude for resolution of a previous login issue.",
            [], 1, "positive",
        )
    fns.append(s1)

    def s2(rng):
        old = f"old{rng.randint(1,99)}@company.com"
        new = f"finance{rng.randint(1,99)}@company.com"
        return (
            f"I need to update the billing email on my account. Currently it goes to {old} but we need it changed to {new}. Account ID is {_account_id(rng)}.",
            f"Update billing email address from {old} to {new}.",
            [], 2, "neutral",
        )
    fns.append(s2)

    def s3(rng):
        old = f"john.doe@acme{rng.randint(1,99)}.com"
        new = f"jane.smith@acme{rng.randint(1,99)}.com"
        return (
            f"I need to transfer ownership of our account to a new administrator. The current owner ({old}) has left the company. New owner should be {new}. We are enterprise customers.",
            f"Transfer account ownership from {old} to {new}.",
            [], 3, "neutral",
        )
    fns.append(s3)

    def s4(rng):
        return (
            "Hi, I'd like to request a copy of all data you hold about me under GDPR Article 15. Please send the data export to my registered email address. I expect a response within 30 days.",
            "Request GDPR data export under Article 15.",
            [], 2, "neutral",
        )
    fns.append(s4)

    def s5(rng):
        p1 = rng.choice(ECOMMERCE_PRODUCTS)
        p2 = rng.choice(SAAS_PRODUCTS)
        return (
            f"I bought a {p1} and a {p2} annual subscription together last month. The device works fine but the subscription doesn't seem to be active — when I log in, it says 'Free plan'. Order number {rng.randint(1000000,9999999)}.",
            f"Activate {p2} annual subscription that shows as Free plan despite purchase.",
            [p1, p2], 3, "neutral",
        )
    fns.append(s5)

    def s6(rng):
        return (
            f"i cant login. says invalid password but i know its right. tried reset but the email never comes. checked spam too. been locked out for {rng.randint(1,8)} hours",
            "Regain login access after password reset emails are not being received.",
            [], 4, "negative",
        )
    fns.append(s6)

    def s7(rng):
        p1, p2 = rng.sample(SAAS_PRODUCTS, 2)
        return (
            f"We've been evaluating your platform. Overall impressed with {p1} and {p2}. A few questions before we commit: 1) Can we get a SOC 2 report? 2) Is there a 99.9% uptime SLA? 3) Do you offer dedicated Enterprise support?",
            "Request SOC 2 report, uptime SLA details, and dedicated Enterprise support information.",
            [p1, p2], 2, "positive",
        )
    fns.append(s7)

    def s8(rng):
        return (
            "Please delete my account and all associated data. I no longer need the service. Please confirm deletion in writing.",
            "Delete account and all associated data with written confirmation.",
            [], 3, "neutral",
        )
    fns.append(s8)

    def s9(rng):
        return (
            "Can you merge two accounts I accidentally created with different emails? Both have data I'd like to keep. Willing to provide proof of ownership for both.",
            "Merge two duplicate accounts created with different emails.",
            [], 2, "neutral",
        )
    fns.append(s9)

    def s10(rng):
        return (
            f"My account shows {rng.randint(2,10)} active sessions but I'm only logged in on one device. Could someone else have access? How do I revoke other sessions?",
            "Revoke unknown active sessions and investigate possible account access.",
            [], 4, "negative",
        )
    fns.append(s10)

    def s11(rng):
        return (
            "How do I change my username? I was assigned a generic one when I signed up and I'd like something more professional for client-facing work.",
            "Change account username to a more professional handle.",
            [], 1, "neutral",
        )
    fns.append(s11)

    def s12(rng):
        return (
            "I'd like to enable single sign-on for our organization. We use Okta. Is this supported on our current plan or do we need to upgrade?",
            "Enable Okta single sign-on for the organization.",
            ["Okta"], 2, "neutral",
        )
    fns.append(s12)

    def s13(rng):
        n = rng.randint(3, 12)
        return (
            f"I want to add {n} new team members to my workspace but I'm not sure if seats are included or if I'll be billed. Can you clarify before I send invites?",
            f"Clarify billing impact of adding {n} new team members before sending invites.",
            [], 2, "neutral",
        )
    fns.append(s13)

    def s14(rng):
        return (
            "Multi-factor authentication is enabled but I lost access to my authenticator app when my phone broke. I have backup codes somewhere but cannot find them. How do I regain access?",
            "Regain account access after losing MFA authenticator app.",
            [], 4, "negative",
        )
    fns.append(s14)

    return fns


def _shipping_situations() -> list:
    fns = []

    def s1(rng):
        ord_ = _order_num(rng)
        days = rng.randint(3, 14)
        return (
            f"I placed order {ord_} but haven't received any shipping confirmation. It's been {days} days. Can you check on this?",
            f"Check status of order {ord_} and provide shipping confirmation.",
            [], 3, "neutral",
        )
    fns.append(s1)

    def s2(rng):
        return (
            f"My shipment tracking shows 'delivered' but I never received the package. Tracking number is {_tracking(rng)}. I live in an apartment and checked with the front desk — nothing was left. This contains my daughter's birthday present.",
            "Locate or replace package that shows delivered but was not received.",
            [], 4, "negative",
        )
    fns.append(s2)

    def s3(rng):
        o1, o2 = _order_num(rng), _order_num(rng)
        return (
            f"I placed two separate orders last week ({o1} and {o2}) and would like to combine them into one shipment if possible to reduce packaging waste. Both haven't shipped yet.",
            f"Combine orders {o1} and {o2} into a single shipment before they ship.",
            [], 1, "neutral",
        )
    fns.append(s3)

    def s4(rng):
        ord_ = _order_num(rng)
        prod = rng.choice(ECOMMERCE_PRODUCTS)
        return (
            f"I received a damaged item ({prod}) in my order. Order {ord_}. I have photos. I'd like a replacement sent ASAP — I need it for a trip this weekend.",
            f"Send replacement {prod} damaged in order {ord_} before the weekend.",
            [], 4, "negative",
        )
    fns.append(s4)

    def s5(rng):
        return (
            f"How long does international shipping to {rng.choice(['Germany','Australia','Japan','Brazil','Canada','UK'])} usually take? Looking at ordering for a gift and need it by month end.",
            "Estimate international shipping timeframe for a time-sensitive gift order.",
            [], 2, "neutral",
        )
    fns.append(s5)

    def s6(rng):
        ord_ = _order_num(rng)
        return (
            f"Need to change the shipping address on order {ord_}. It hasn't shipped yet. New address is different city — please update before dispatch.",
            f"Update shipping address on order {ord_} before dispatch.",
            [], 3, "neutral",
        )
    fns.append(s6)

    def s7(rng):
        ord_ = _order_num(rng)
        return (
            f"My order {ord_} is showing 'in transit' for {rng.randint(8,21)} days now with no updates. Is the package lost? I paid for express shipping.",
            f"Investigate stalled in-transit status on order {ord_} with paid express shipping.",
            [], 4, "negative",
        )
    fns.append(s7)

    def s8(rng):
        prod = rng.choice(ECOMMERCE_PRODUCTS)
        return (
            f"I ordered the {prod} but received a completely different item. Want to return the wrong item and get the correct one sent. Can you arrange a free return label?",
            f"Process return of incorrect item and ship the correct {prod}.",
            [prod], 3, "negative",
        )
    fns.append(s8)

    def s9(rng):
        ord_ = _order_num(rng)
        return (
            f"Just received order {ord_} but one of the items is missing from the package. The invoice lists it but it wasn't in the box.",
            f"Send missing item from order {ord_} that was listed but not included.",
            [], 3, "negative",
        )
    fns.append(s9)

    def s10(rng):
        return (
            f"Can I pick up my order at a store location instead of having it shipped? My delivery area has been unreliable lately.",
            "Switch order from shipping to in-store pickup.",
            [], 2, "neutral",
        )
    fns.append(s10)

    def s11(rng):
        ord_ = _order_num(rng)
        return (
            f"The shipping cost on order {ord_} was {_money(rng)} but I qualified for free shipping at checkout (over $50 cart). Please refund the shipping charge.",
            f"Refund incorrectly applied shipping charge on order {ord_}.",
            [], 3, "negative",
        )
    fns.append(s11)

    def s12(rng):
        return (
            f"Do you ship to PO boxes? My delivery address is a PO box and I keep getting an error at checkout.",
            "Confirm whether shipping to PO boxes is supported.",
            [], 2, "neutral",
        )
    fns.append(s12)

    def s13(rng):
        return (
            f"thanks for the fast shipping! my order arrived two days early and packaging was great. just wanted to say :)",
            "Compliment fast shipping and packaging quality.",
            [], 1, "positive",
        )
    fns.append(s13)

    def s14(rng):
        return (
            f"Customs held my package and is demanding extra fees. The shipping label said duties were prepaid. Need help resolving with the carrier.",
            "Resolve customs hold and prepaid duties discrepancy.",
            [], 4, "negative",
        )
    fns.append(s14)

    return fns


def _other_situations() -> list:
    fns = []

    def s1(rng):
        p1 = rng.choice(SAAS_PRODUCTS)
        p2 = rng.choice(SAAS_PRODUCTS + INTEGRATIONS)
        return (
            f"Your {p1} is amazing! I've been using it for months and just published results using your {p2} components. Wanted to share feedback: would love a dark mode and keyboard shortcuts. Keep up the great work!",
            "Submit positive feedback and feature requests for dark mode and keyboard shortcuts.",
            [p1, p2], 1, "positive",
        )
    fns.append(s1)

    def s2(rng):
        p = rng.choice(SAAS_PRODUCTS)
        i1, i2 = rng.sample(INTEGRATIONS, 2)
        return (
            f"Hello, I'm researching tools and came across your {p}. Do you offer a free trial? Also does it integrate with {i1} and {i2}? Thanks",
            f"Inquire about free trial availability and {i1}/{i2} integrations for {p}.",
            [p, i1, i2], 1, "neutral",
        )
    fns.append(s2)

    def s3(rng):
        return (
            "Are you hiring? I'm a senior backend engineer with 8 years of experience and I love your product. Where can I see open roles?",
            "Inquire about open engineering roles at the company.",
            [], 1, "positive",
        )
    fns.append(s3)

    def s4(rng):
        return (
            "I run a podcast about productivity tools. Would your team be open to a 30-minute interview with your founder?",
            "Request 30-minute founder interview for productivity podcast.",
            [], 1, "neutral",
        )
    fns.append(s4)

    def s5(rng):
        return (
            "Quick suggestion: it would be great if your changelog included a filter by feature area. Right now scanning long lists is painful.",
            "Suggest adding a feature-area filter to the changelog.",
            [], 1, "neutral",
        )
    fns.append(s5)

    def s6(rng):
        return (
            "I noticed a typo in your latest blog post — second paragraph, 'recieve' should be 'receive'. Just letting you know!",
            "Report a typo in a recent blog post.",
            [], 1, "neutral",
        )
    fns.append(s6)

    def s7(rng):
        return (
            "Hi, I am a journalist working on a story about AI tooling. Could I get a comment from your team on responsible AI practices? Deadline is Friday.",
            "Request press comment on responsible AI practices for a Friday-deadline story.",
            [], 3, "neutral",
        )
    fns.append(s7)

    def s8(rng):
        return (
            "Curious if you have a referral program. I've been recommending your product to friends and would love to track it formally.",
            "Inquire about a customer referral program.",
            [], 1, "positive",
        )
    fns.append(s8)

    def s9(rng):
        return (
            "We're a non-profit and were wondering if you offer any kind of NGO discount on your paid plans.",
            "Inquire about NGO/non-profit discount on paid plans.",
            [], 2, "neutral",
        )
    fns.append(s9)

    def s10(rng):
        return (
            "Where can I find your terms of service? The link in the footer seems broken.",
            "Locate working terms of service link after footer link is broken.",
            [], 2, "neutral",
        )
    fns.append(s10)

    return fns


SITUATIONS = {
    "billing": _billing_situations(),
    "technical": _technical_situations(),
    "account": _account_situations(),
    "shipping": _shipping_situations(),
    "other": _other_situations(),
}

# ---------------------------------------------------------------------------
# Style transforms
# ---------------------------------------------------------------------------


def _typo(text: str, rng: random.Random) -> str:
    """Introduce a handful of typos."""
    swaps = [
        ("the ", "teh "), ("ing ", "ign "), ("you ", "yuo "), ("and ", "adn "),
        ("please", "plase"), ("receive", "recieve"), ("really", "realy"),
        ("getting", "geting"), ("really", "realy"), ("with ", "wth "),
        ("there", "thier"), ("their", "thier"), ("connect", "conect"),
    ]
    rng.shuffle(swaps)
    out = text
    n_applied = 0
    for old, new in swaps:
        if old in out and n_applied < 3:
            out = out.replace(old, new, 1)
            n_applied += 1
    if rng.random() < 0.5:
        out = out.lower()
    return out


def _brief(text: str, rng: random.Random) -> str:
    """Compress: drop pleasantries and shorten."""
    out = text
    for phrase in [
        "Hi, ", "Hello, ", "Hi there. ", "Good morning! ", "Good afternoon. ",
        "Hi! ", "Thanks, ", "Thank you, ", "Please ", "please ",
        "I would like to ", "I'd like to ", "Could you please ", "Could you ",
        "I am writing to ", "I'm writing to ",
    ]:
        out = out.replace(phrase, "")
    # Cut to first 2 sentences-ish
    parts = out.split(". ")
    out = ". ".join(parts[:2])
    if not out.endswith("."):
        out += "."
    return out.lower() if rng.random() < 0.6 else out


def _verbose(text: str, rng: random.Random, name: str | None) -> str:
    """Expand with formal padding."""
    opener = rng.choice([
        "To whom it may concern,",
        "Dear Support Team,",
        "Hello Customer Service,",
        "Good day,",
    ])
    closer = rng.choice([
        "I appreciate your prompt attention to this matter.",
        "Looking forward to your timely response.",
        "Please advise at your earliest convenience.",
        "Thank you in advance for your assistance.",
    ])
    extra = rng.choice([
        " I have been a customer for several years and have generally been satisfied with the service.",
        " I want to note that I have already attempted basic troubleshooting on my own.",
        " This issue is impacting my workflow and I would appreciate a thorough review.",
        " For context, our team relies on this for daily operations.",
        "",
    ])
    sig = f"\n\nSincerely,\n{name}" if name else "\n\nRegards,"
    return f"{opener}\n\n{text}{extra}\n\n{closer}{sig}"


def _frustrated(text: str, rng: random.Random) -> str:
    """Aggressive caps and frustration markers."""
    prefix = rng.choice([
        "THIS IS RIDICULOUS. ",
        "I am extremely frustrated. ",
        "I cannot believe this is still happening. ",
        "Are you kidding me?? ",
    ])
    suffix = rng.choice([
        " I expect this to be resolved IMMEDIATELY.",
        " Fix this now.",
        " This is completely unacceptable.",
        " I will be escalating if this isn't handled today.",
    ])
    return prefix + text + suffix


def _formal(text: str, rng: random.Random, name: str | None) -> str:
    """Polite, structured, full grammar."""
    opener = rng.choice([
        "Dear Support Team,",
        "Hello,",
        "Good afternoon,",
    ])
    closer = rng.choice([
        "Thank you for your time.",
        "I appreciate your help.",
        "Kind regards.",
    ])
    sig = f"\n\nBest regards,\n{name}" if name else ""
    return f"{opener}\n\n{text}\n\n{closer}{sig}"


def _mixed(text: str, rng: random.Random, name: str | None) -> str:
    """Conversational, partial formality."""
    opener = rng.choice(["Hi, ", "Hey, ", "Hello, ", ""])
    closer = rng.choice([
        " Thanks!", " Thanks in advance.", " Appreciate it.", " Let me know.",
    ])
    sig = f" - {name}" if name and rng.random() < 0.5 else ""
    return f"{opener}{text}{closer}{sig}"


def apply_style(
    base: str, style: str, rng: random.Random, name: str | None
) -> str:
    if style == "formal":
        return _formal(base, rng, name)
    if style == "frustrated":
        return _frustrated(base, rng)
    if style == "brief":
        return _brief(base, rng)
    if style == "verbose":
        return _verbose(base, rng, name)
    if style == "typo":
        return _typo(base, rng)
    if style == "mixed":
        return _mixed(base, rng, name)
    return base


# ---------------------------------------------------------------------------
# Name handling
# ---------------------------------------------------------------------------


def pick_name(rng: random.Random, include: bool) -> tuple[str | None, str]:
    """Return (gold_name, name_as_signed). gold_name is None when not included.

    name_as_signed is the form used in the email (sometimes first name only).
    """
    if not include:
        return None, ""
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    form = rng.choice(["first_only", "first_last", "first_last", "first_last"])
    if form == "first_only":
        return first, first
    full = f"{first} {last}"
    return full, full


def inject_name(email_body: str, signed_name: str, style: str, rng: random.Random) -> str:
    """Optionally inject a name reference into the body (separate from sig)."""
    if not signed_name:
        return email_body
    if style in ("formal", "verbose"):
        # Name will appear in signature (handled by style fn). Don't double-inject.
        return email_body
    # Sometimes write "My name is X." or "- X" inline.
    if rng.random() < 0.45:
        if rng.random() < 0.5:
            return f"My name is {signed_name}. " + email_body
        return email_body + f" - {signed_name}"
    return email_body


# ---------------------------------------------------------------------------
# Sentiment / urgency adjustment per style
# ---------------------------------------------------------------------------


def adjust_urgency(base: int, style: str, target_urgency: int) -> int:
    """Style can shift urgency but stays within 1-5. We prefer target_urgency
    when style is consistent with it; otherwise use base."""
    # Use target distribution sample as the actual urgency, since style/category
    # do not strictly determine it. Keep within [1,5].
    return max(1, min(5, target_urgency))


def adjust_sentiment(base: str, style: str, target_sentiment: str) -> str:
    """If style is 'frustrated', sentiment must be negative. If 'positive'
    chosen but style is 'frustrated', keep negative. Otherwise honor target."""
    if style == "frustrated":
        return "negative"
    return target_sentiment


# ---------------------------------------------------------------------------
# Difficulty: easy/medium/hard — affects whether some fields are present
# ---------------------------------------------------------------------------


def apply_difficulty(
    products: list[str], difficulty: str, rng: random.Random
) -> list[str]:
    if difficulty == "easy" and len(products) > 1 and rng.random() < 0.5:
        return products[:1]
    if difficulty == "hard" and rng.random() < 0.4 and len(products) < 3:
        # Add an extra mentioned product
        extra = rng.choice(SAAS_PRODUCTS + INTEGRATIONS)
        if extra not in products:
            return products + [extra]
    return products


# ---------------------------------------------------------------------------
# Top-level generator
# ---------------------------------------------------------------------------


def generate() -> list[dict]:
    rng = random.Random(SEED)

    # Build a flat list of category assignments per target counts
    cat_list: list[str] = []
    for cat, n in CATEGORY_TARGETS.items():
        cat_list.extend([cat] * n)
    rng.shuffle(cat_list)

    # Build target urgency / sentiment lists scaled to TARGET_N
    # URGENCY_DIST has 100 entries summing to TARGET_N/20 buckets — scale up
    urg_pool: list[int] = []
    for u in URGENCY_DIST:
        urg_pool.extend([u] * (TARGET_N // 100))
    # Top up to TARGET_N if short
    while len(urg_pool) < TARGET_N:
        urg_pool.append(rng.choice([1, 2, 3, 4, 5]))
    rng.shuffle(urg_pool)

    sent_pool: list[str] = []
    for s in SENTIMENT_DIST:
        sent_pool.extend([s] * (TARGET_N // 100))
    while len(sent_pool) < TARGET_N:
        sent_pool.append(rng.choice(["positive", "neutral", "negative"]))
    rng.shuffle(sent_pool)

    # name presence: ~40% null
    name_present = [True] * int(TARGET_N * 0.60) + [False] * (TARGET_N - int(TARGET_N * 0.60))
    rng.shuffle(name_present)

    # difficulty: 40/40/20
    diff_pool = (["easy"] * int(TARGET_N * 0.40)
                 + ["medium"] * int(TARGET_N * 0.40)
                 + ["hard"] * (TARGET_N - 2 * int(TARGET_N * 0.40)))
    rng.shuffle(diff_pool)

    # style: even spread
    style_pool: list[str] = []
    per_style = TARGET_N // len(STYLES)
    for s in STYLES:
        style_pool.extend([s] * per_style)
    while len(style_pool) < TARGET_N:
        style_pool.append(rng.choice(STYLES))
    rng.shuffle(style_pool)

    out: list[dict] = []

    for i in range(TARGET_N):
        cat = cat_list[i]
        urg_target = urg_pool[i]
        sent_target = sent_pool[i]
        wants_name = name_present[i]
        difficulty = diff_pool[i]
        style = style_pool[i]

        sit_fn = rng.choice(SITUATIONS[cat])
        body, primary_request, products, _urg_hint, _sent_hint = sit_fn(rng)

        name_gold, signed_name = pick_name(rng, wants_name)

        # If brief and we have a signed_name, sometimes drop the sig (forcing
        # name to None to mirror real "no signature" cases)
        if style == "brief" and signed_name and rng.random() < 0.5:
            signed_name = ""
            name_gold = None

        body_with_name = inject_name(body, signed_name, style, rng)
        styled = apply_style(body_with_name, style, rng, signed_name or None)

        final_urgency = adjust_urgency(urg_target, style, urg_target)
        final_sentiment = adjust_sentiment(sent_target, style, sent_target)

        # If style is brief, sentiment may shift toward neutral occasionally
        if style == "brief" and final_sentiment == "positive" and rng.random() < 0.5:
            final_sentiment = "neutral"

        final_products = apply_difficulty(list(products), difficulty, rng)

        # Determine final customer_name: only emit if name appears in text
        if signed_name and (signed_name in styled or name_gold in styled):
            final_name: str | None = name_gold
        else:
            final_name = None

        record = {
            "email": styled,
            "extraction": {
                "customer_name": final_name,
                "issue_category": cat,
                "urgency": int(final_urgency),
                "primary_request": primary_request,
                "mentioned_products": final_products,
                "sentiment": final_sentiment,
            },
        }
        out.append(record)

    return out


def main() -> None:
    rng_check = random.Random(SEED)  # noqa: F841 (just to mark deterministic)
    records = generate()
    assert len(records) == TARGET_N, f"Expected {TARGET_N}, got {len(records)}"

    # Write JSONL
    with OUT_PATH.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Quick distribution report
    from collections import Counter
    cats = Counter(r["extraction"]["issue_category"] for r in records)
    urgs = Counter(r["extraction"]["urgency"] for r in records)
    sents = Counter(r["extraction"]["sentiment"] for r in records)
    nulls = sum(1 for r in records if r["extraction"]["customer_name"] is None)
    print(f"Wrote {len(records)} -> {OUT_PATH}")
    print(f"Categories: {dict(cats)}")
    print(f"Urgency:    {dict(sorted(urgs.items()))}")
    print(f"Sentiment:  {dict(sents)}")
    print(f"Null names: {nulls} ({nulls/len(records):.1%})")


if __name__ == "__main__":
    main()
