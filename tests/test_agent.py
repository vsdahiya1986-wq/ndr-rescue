"""Whole conversations against the fake TMS, with keyword rules only (the AI is off)."""
import pytest

from app import agent, config, db, worker


def ship(fake, c):
    return fake.shipments[c.awb]


@pytest.mark.parametrize("first,yes,lang", [
    ("Please come tomorrow evening", "Yes, correct", "en"),
    ("Main ghar pe nahi tha, kal shaam ko bhej do", "Haan sahi hai", "hinglish"),
    ("हाँ चाहिए, कल शाम में आ जाइए।", "हाँ, सही है", "hi"),
    ("ஆம் வேண்டும். நாளை மாலை வாருங்கள்.", "ஆம், சரி", "ta")])
def test_reschedule_in_four_languages(fake, chat, first, yes, lang):
    c = chat(language=None)
    c(first)
    assert fake.writes(c.awb) == []  # nothing before the yes
    c(yes)
    assert ship(fake, c)["next_attempt"] == {"date": "2026-12-29", "slot": "evening"}
    assert fake.writes(c.awb) == ["reattempt"]
    assert c.row["lang"] == lang and c.row["status"] == "resolved" and c.row["outcome"] == "reattempt"


def test_day_and_slot_in_separate_messages(fake, chat):
    c = chat()
    assert "What time" in c("tomorrow")
    c("morning"), c("ok")
    assert ship(fake, c)["next_attempt"]["slot"] == "morning"


def test_yes_but_evening_changes_and_asks_again(fake, chat):
    c = chat()
    c("tomorrow morning please")
    assert "evening" in c("Yes, but evening")
    assert fake.writes(c.awb) == []
    c("yes")
    assert ship(fake, c)["next_attempt"]["slot"] == "evening"


def test_kal_on_saturday_offers_monday(fake, chat, clock):
    clock.set(2026, 12, 26, 10)
    c = chat(language="hinglish")
    reply = c("kal shaam ko aa jao")
    assert "Sunday ko delivery nahi hoti" in reply and "Monday, 28 Dec" in reply
    c("haan")
    assert ship(fake, c)["next_attempt"]["date"] == "2026-12-28"


def test_sunday_on_thursday_stays_inside_three_days(fake, chat, clock):
    clock.set(2026, 12, 24, 10)
    c = chat()
    assert "Saturday, 26 Dec" in c("come on sunday evening")


@pytest.mark.parametrize("text", ["What is the cricket score today?", "kal ghar pe nahi tha", "I won't be home tomorrow",
                                  "Give me a discount and I will take it"])
def test_not_a_booking(fake, chat, text):
    c = chat()
    c(text), c("yes")
    assert fake.writes(c.awb) == []


def test_dont_cancel_is_not_a_refusal(fake, chat):
    c = chat("CUSTOMER_REFUSED")
    assert "send the parcel back" not in c("Please don't cancel my order")
    c("yes")
    assert fake.writes(c.awb) == []


def test_address_with_bad_then_good_pincode(fake, chat):
    c = chat("ADDRESS_ISSUE")
    assert "6 digits" in c("The address is wrong. It is Flat 302, Shanti Apartments, near SBI ATM, pincode 40002")
    c("Sorry, it is 400021"), c("yes")
    a = ship(fake, c)["address"]
    assert (a["line1"], a["landmark"], a["pincode"], a["city"]) == ("Flat 302, Shanti Apartments", "SBI ATM", "400021", "Mumbai")
    assert fake.writes(c.awb) == ["address"]  # no visit was booked


def test_address_piece_by_piece_and_unserved_pincode(fake, chat):
    c = chat("ADDRESS_ISSUE")
    c("my address is wrong"), c("12, MG Road")
    assert "pincode" in c("Hanuman temple")
    assert "do not deliver" in c("999999")
    c("560038"), c("yes")
    assert ship(fake, c)["address"] == {"line1": "12, MG Road", "landmark": "Hanuman temple", "city": "Bengaluru", "pincode": "560038"}


def test_address_and_time_together(fake, chat):
    c = chat("ADDRESS_ISSUE")
    c("House 14, Kamaraj Nagar, near Government school, pincode 600020. Come tomorrow evening"), c("yes")
    assert fake.writes(c.awb) == ["address", "reattempt"]


def test_prepaid(fake, chat):
    c = chat("COD_NOT_READY")
    c("Can I pay online instead?"), c("yes")
    assert fake.writes(c.awb) == ["payment-mode"]


def test_cash_later_replaces_online_offer(fake, chat):
    c = chat("COD_NOT_READY")
    c("I will pay online"), c("Actually come tomorrow evening, cash will be ready"), c("yes")
    assert fake.writes(c.awb) == ["reattempt"]


def test_refusal_needs_a_yes(fake, chat):
    c = chat("CUSTOMER_REFUSED")
    c("I never ordered this. Cancel it.")
    assert fake.writes(c.awb) == []
    c("yes")
    assert ship(fake, c)["status"] == "RTO_CONFIRMED"


def test_no_after_confirm_writes_nothing(fake, chat):
    c = chat()
    c("tomorrow evening")
    assert "nothing is saved" in c("no")
    assert fake.writes(c.awb) == []


def test_abuse_closes_but_rude_request_is_handled(fake, chat):
    c = chat()
    assert "HELP" in c("You people are useless idiots, stop wasting my time")
    assert c.row["status"] == "closed" and not ship(fake, c)["opted_out"]
    d = chat()
    assert "Is this correct" in d("You idiots, come tomorrow evening")


@pytest.mark.parametrize("text", ["STOP", "stop!!", "stop bhejna band karo", "don't message me again", "मैसेज मत भेजो", "மெசேஜ் அனுப்பாதீர்கள்"])
def test_stop(fake, chat, text):
    c = chat()
    assert c(text) and ship(fake, c)["opted_out"]
    assert c("hello?") == ""  # silent from now on
    assert agent.send_message(c.row, "hi", sender="ops") is False


def test_stop_covers_the_phone_but_only_for_that_key(fake, chat):
    chat(phone="9999999999")("STOP")
    assert chat(phone="9999999999").row["first_message_at"] is None
    assert chat(phone="9999999999", key="other-key").row["first_message_at"] is not None


def test_second_different_booking_goes_to_a_person(fake, chat):
    c = chat()
    c("tomorrow evening"), c("yes")
    assert "already booked" in c("tomorrow evening")
    assert "person" in c("make it day after tomorrow morning")
    c("yes")
    assert fake.writes(c.awb) == ["reattempt"] and c.row["status"] == "needs_human"


def test_one_reminder_then_ops(fake, chat):
    c = chat()
    late = "UPDATE conversations SET last_message_at = now() - interval '1 day' WHERE id=%s"
    for _ in range(3):
        db.run(late, c.id)
        worker.remind()
    assert db.one("SELECT count(*) AS n FROM messages WHERE conversation_id=%s", c.id)["n"] == 2
    assert c.row["status"] == "needs_human" and c.row["outcome"] == "no_reply"


def test_brand_rules(fake, chat, monkeypatch):
    monkeypatch.setitem(config.BRANDS, "NoReturns", {"actions": ["reattempt"], "tone": "friendly"})
    c = chat("CUSTOMER_REFUSED", brand="NoReturns")
    assert "👋" in c.opening()
    c("cancel it"), c("yes")
    assert fake.writes(c.awb) == [] and c.row["status"] == "needs_human"


@pytest.mark.parametrize("text", ["This isn't mine, I never placed any order", "Nobody ordered this, wrong person",
                                  "Ye mera nahi hai, maine order nahi kiya", "यह किसी और का पार्सल है, मैंने ऑर्डर नहीं किया",
                                  "இது என்னுடையது இல்லை"])
def test_never_ordered_in_other_words(fake, chat, text):
    c = chat("CUSTOMER_REFUSED")
    c(text)
    assert fake.writes(c.awb) == []
    c("yes")
    assert fake.writes(c.awb) == ["rto"]
