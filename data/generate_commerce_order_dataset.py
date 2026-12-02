"""Build a curated, enterprise-grade Restaurant (Cafe De Pasta) & E-Commerce
Autonomous Ordering Chatbot fine-tuning dataset grounded in:
- C:\\Users\\softs\\Documents\\Multivendor\\llms-full.txt (101 real dishes, BDT prices, slugs, policies)
- Multivendor Laravel REST API v1 & Ecommerce-project API v2 (cart, coupon, address, order, track, cancel)

Outputs ChatML JSONL (`train`: 800 rows, `eval`: 40 rows) ready for Unsloth Studio
and Qwen3-4B-Instruct-2507.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

SEED = 202611292
RNG = random.Random(SEED)

LLMS_FULL_PATH = Path(r"C:\Users\softs\Documents\Multivendor\llms-full.txt")
OUT_DIR = Path(r"c:\Users\softs\Documents\Unsloth")
TRAIN_PATH = OUT_DIR / "softsasi_commerce_order_train.jsonl"
EVAL_PATH = OUT_DIR / "softsasi_commerce_order_eval.jsonl"

SYSTEM_AGENT = (
    "You are Commerce-1-Order-AI by Softsasi, an enterprise-grade autonomous ordering, "
    "customer support, and table-reservation assistant for restaurants (such as Cafe De Pasta, "
    "Court Para, Kushtia) and multi-vendor e-commerce stores.\n"
    "Rules:\n"
    "1. Never invent dishes, prices, stock, or order statuses; ground answers in catalog "
    "and tool outputs.\n"
    "2. Emit structured `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>` JSON "
    "for catalog search, cart add/update/remove, coupon checks, order placement, tracking, "
    "cancellation, table booking, and human escalation.\n"
    "3. Confirm itemized subtotal, delivery charge (৳60 for Cafe De Pasta Kushtia), "
    "address, phone, and payment method before calling `place_order`.\n"
    "4. Respect the 5-minute pre-kitchen cancellation window and 11:00 AM–11:00 PM hours.\n"
    "5. Reply naturally in the user's language (English, Bangla, or Banglish)."
)

SYSTEM_JSON_ROUTER = (
    "You are Softsasi Commerce NLU & Order-Routing Engine. Parse customer messages "
    "(English, Bangla, or Banglish) strictly into valid JSON with keys: "
    "`intent`, `language`, `items`, `delivery_info`, `payment_method`, `order_ref`, "
    "`requires_confirmation`, `requires_human`, `tool_suggestion`."
)

ECOM_CATALOG = [
    {"id": 401, "sku": "EL-ANC-09", "name": "Aura Pro ANC Wireless Headphones", "category": "Electronics", "price": 3490, "variants": ["Matte Black", "Midnight Blue"], "stock": 14, "shipping": 80},
    {"id": 402, "sku": "EL-PWR-20", "name": "VoltMax 20000mAh 65W PD Power Bank", "category": "Electronics", "price": 2290, "variants": ["Space Gray", "White"], "stock": 22, "shipping": 80},
    {"id": 403, "sku": "FA-POL-12", "name": "Softsasi Premium Cotton Polo", "category": "Fashion", "price": 890, "variants": ["M-Navy", "L-Navy", "XL-Olive"], "stock": 35, "shipping": 60},
    {"id": 404, "sku": "FA-SNK-04", "name": "UrbanGlide Knit Running Sneakers", "category": "Footwear", "price": 2650, "variants": ["41-Charcoal", "42-Charcoal", "43-White"], "stock": 8, "shipping": 100},
    {"id": 405, "sku": "HM-BLD-03", "name": "NutriBlend 750W Kitchen Mixer Grinder", "category": "Home Appliances", "price": 4200, "variants": ["Silver-3Jar"], "stock": 5, "shipping": 120},
    {"id": 406, "sku": "GR-OLV-01", "name": "Mediterranean Extra Virgin Olive Oil 1L", "category": "Grocery", "price": 1450, "variants": ["1L Tin"], "stock": 19, "shipping": 60},
    {"id": 407, "sku": "EL-KBD-75", "name": "MechaType 75% Wireless Mechanical Keyboard", "category": "Electronics", "price": 4850, "variants": ["Brown Switch", "Red Switch"], "stock": 0, "shipping": 100},
    {"id": 408, "sku": "FA-BAG-18", "name": "Nomad Waterproof Laptop Backpack 16-inch", "category": "Accessories", "price": 1890, "variants": ["Obsidian", "Slate"], "stock": 11, "shipping": 70},
]

KUSHTIA_AREAS = [
    "Holding 24, Court Para, Kushtia",
    "House 11, Mojompur Gate, Kushtia",
    "Road 3, NS Road, Kushtia-7000",
    "18 Police Line Road, Kushtia",
    "56 Thanapara, Kushtia",
    "Amlapara Bazar Lane, Kushtia",
    "Islamic University Gate Pickup Point, Kushtia",
]

NAMES = ["Arafat Rahman", "Nusrat Jahan", "Tanvir Ahmed", "Farhana Islam", "Sabbir Hossain", "Mehedi Hasan", "Tasnim Tabassum", "Rakibul Islam"]
PHONES = ["01711223344", "01819445566", "01912778899", "01675334455", "01755889900", "01314556677"]
COUPONS = [
    ("PASTA10", 0.10, 300),
    ("CDP20", 0.20, 500),
    ("SOFTSASI50", 50, 400),
    ("FREESHIP", 60, 450),
]


def parse_cdp_menu() -> list[dict[str, Any]]:
    text = LLMS_FULL_PATH.read_text(encoding="utf-8")
    items: list[dict[str, Any]] = []
    cur_cat = ""
    cat_url = ""
    for line in text.splitlines():
        m_cat = re.match(r"^### Category \d+: (.+?) \(\d+ items\)", line.strip())
        if m_cat:
            cur_cat = m_cat.group(1).strip()
            continue
        if line.strip().startswith("Category URL:"):
            cat_url = line.split("Category URL:", 1)[1].strip()
            continue
        m_item = re.match(
            r"^- \*\*(.+?)\*\* — ৳(\d+) BDT \| \[Order Link\]\((https://cafedepasta\.com/product/([^)]+))\)",
            line.strip(),
        )
        if m_item:
            name, price_s, url, slug = m_item.groups()
            num_m = re.search(r"cdp-(\d+)$", slug)
            item_id = int(num_m.group(1)) if num_m else len(items) + 1
            items.append(
                {
                    "id": item_id,
                    "name": name.strip(),
                    "price": int(price_s),
                    "url": url.strip(),
                    "slug": slug.strip(),
                    "category": cur_cat,
                    "category_url": cat_url,
                }
            )
    assert len(items) == 101, f"Expected 101 Cafe De Pasta menu items, found {len(items)}"
    return items


def tool_call(name: str, args: dict[str, Any]) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def tool_result(name: str, payload: dict[str, Any]) -> str:
    return f"[TOOL_RESULT name={name}]\n" + json.dumps(payload, ensure_ascii=False)


def gen_cdp_order_examples(menu: list[dict[str, Any]], count: int = 480) -> list[dict[str, Any]]:
    rows = []
    by_slug = {m["slug"]: m for m in menu}
    popular = [
        m for m in menu
        if any(k in m["category"] for k in ["Pasta", "Burger", "Pizza", "Krushers", "Student Combo", "Chicken", "Nachos", "Coffee", "Family Pack", "Subway", "Noodles", "French Fry"])
    ]
    for i in range(count):
        picked = RNG.sample(popular, RNG.choice([1, 2, 2, 3, 4]))
        qtys = [RNG.choice([1, 1, 2]) for _ in picked]
        subtotal = sum(it["price"] * q for it, q in zip(picked, qtys))
        delivery = 60
        use_coupon = (i % 4 == 0) and subtotal >= 350
        coupon_code = None
        discount = 0
        if use_coupon:
            c_code, c_val, min_amt = RNG.choice(COUPONS)
            if subtotal >= min_amt:
                coupon_code = c_code
                discount = int(round(subtotal * c_val)) if c_val < 1 else int(c_val)
        grand_total = max(0, subtotal - discount) + delivery

        cust_name = RNG.choice(NAMES)
        phone = RNG.choice(PHONES)
        addr = RNG.choice(KUSHTIA_AREAS)
        pay_mode = RNG.choice(["cash_on_delivery", "piprapay_bkash", "piprapay_nagad", "piprapay_card"])
        pay_label = {
            "cash_on_delivery": "Cash on Delivery (COD)",
            "piprapay_bkash": "bKash via PipraPay",
            "piprapay_nagad": "Nagad via PipraPay",
            "piprapay_card": "Visa/Mastercard via PipraPay",
        }[pay_mode]

        lang_style = ["en", "bn", "banglish"][i % 3]
        item_desc_en = ", ".join(f"{q}x {it['name']}" for it, q in zip(picked, qtys))
        item_desc_bn = ", ".join(f"{q}টা {it['name']}" for it, q in zip(picked, qtys))

        if lang_style == "en":
            u1 = f"Hi, I want to order {item_desc_en} from Cafe De Pasta. Please add them to my cart."
            if use_coupon and coupon_code:
                u1 += f" Also apply coupon {coupon_code}."
        elif lang_style == "bn":
            u1 = f"হ্যালো, আমি Cafe De Pasta থেকে {item_desc_bn} অর্ডার করতে চাই। কার্টে অ্যাড করুন।"
            if use_coupon and coupon_code:
                u1 += f" কুপন {coupon_code} অ্যাপ্লাই করবেন।"
        else:
            u1 = f"Vai Cafe De Pasta theke {item_desc_bn} order korbo, cart e add koren."
            if use_coupon and coupon_code:
                u1 += f" {coupon_code} coupon ta apply koiren."

        cart_calls = "\n".join(
            tool_call("add_to_cart", {"store": "cafedepasta", "product_id": it["id"], "slug": it["slug"], "quantity": q})
            for it, q in zip(picked, qtys)
        )
        if coupon_code:
            cart_calls += "\n" + tool_call("apply_coupon", {"store": "cafedepasta", "coupon_code": coupon_code})

        cart_res = tool_result(
            "cart_summary",
            {
                "store": "Cafe De Pasta",
                "items": [{"id": it["id"], "name": it["name"], "qty": q, "unit_price_bdt": it["price"], "line_total_bdt": it["price"] * q} for it, q in zip(picked, qtys)],
                "subtotal_bdt": subtotal,
                "coupon_applied": coupon_code,
                "discount_bdt": discount,
                "delivery_fee_bdt": delivery,
                "grand_total_bdt": grand_total,
                "estimated_delivery": "30–45 minutes",
            },
        )

        lines_md = "\n".join(f"- {q} × **{it['name']}** — ৳{it['price'] * q} BDT" for it, q in zip(picked, qtys))
        disc_line = f"\n- **Coupon (`{coupon_code}`):** -৳{discount} BDT" if discount else ""

        if lang_style == "en":
            a_confirm = (
                f"I added those items to your Cafe De Pasta cart:\n{lines_md}\n"
                f"- **Subtotal:** ৳{subtotal} BDT{disc_line}\n"
                f"- **Kushtia Delivery Fee:** ৳{delivery} BDT\n"
                f"- **Total Payable:** **৳{grand_total} BDT** *(ETA: 30–45 mins)*\n\n"
                f"Before I place the order, please confirm:\n"
                f"1. **Delivery Address** (in Kushtia) & **Phone Number**\n"
                f"2. **Payment Method** (Cash on Delivery, or PipraPay: bKash, Nagad, Rocket, Upay, Visa/Mastercard)"
            )
            u2 = f"Confirm order. Name: {cust_name}, Phone: {phone}, Address: {addr}, Payment: {pay_label}."
        elif lang_style == "bn":
            a_confirm = (
                f"আপনার Cafe De Pasta কার্টে আইটেমগুলো যুক্ত করা হয়েছে:\n{lines_md}\n"
                f"- **সাবটোটাল:** ৳{subtotal} BDT{disc_line}\n"
                f"- **ডেলিভারি চার্জ (কুষ্টিয়া):** ৳{delivery} BDT\n"
                f"- **মোট বিল:** **৳{grand_total} BDT** *(সম্ভাব্য সময়: ৩০–৪৫ মিনিট)*\n\n"
                f"অর্ডারটি চূড়ান্ত করতে অনুগ্রহ করে নিচের তথ্য নিশ্চিত করুন:\n"
                f"১. **ডেলিভারি ঠিকানা** ও **মোবাইল নম্বর**\n"
                f"২. **পেমেন্ট মাধ্যম** (ক্যাশ অন ডেলিভারি অথবা PipraPay: bKash, Nagad, Rocket, Upay, কার্ড)"
            )
            u2 = f"কনফার্ম করুন। নাম: {cust_name}, ফোন: {phone}, ঠিকানা: {addr}, পেমেন্ট: {pay_label}।"
        else:
            a_confirm = (
                f"Apnar Cafe De Pasta cart ready:\n{lines_md}\n"
                f"- **Subtotal:** ৳{subtotal} BDT{disc_line}\n"
                f"- **Delivery Charge:** ৳{delivery} BDT\n"
                f"- **Grand Total:** **৳{grand_total} BDT** *(30–45 min delivery)*\n\n"
                f"Order confirm korar age please bolen:\n"
                f"1. **Delivery Address** ar **Phone Number**\n"
                f"2. **Payment Method** (COD naki PipraPay bKash/Nagad/Card)"
            )
            u2 = f"Ok confirm koren. Name {cust_name}, Phone {phone}, Address {addr}, Payment {pay_label}."

        order_id = 104000 + i * 7 + RNG.randint(1, 5)
        place_call = tool_call(
            "place_order",
            {
                "store": "cafedepasta",
                "customer_name": cust_name,
                "phone": phone,
                "delivery_address": addr,
                "payment_method": pay_mode,
                "coupon_code": coupon_code,
                "expected_total_bdt": grand_total,
            },
        )
        place_res = tool_result(
            "place_order",
            {
                "status": "placed",
                "order_id": order_id,
                "payment_method": pay_mode,
                "payment_status": "unpaid" if pay_mode == "cash_on_delivery" else "awaiting_piprapay",
                "checkout_url": None if pay_mode == "cash_on_delivery" else f"https://cafedepasta.com/checkout-details?order_id={order_id}",
                "total_bdt": grand_total,
                "track_url": f"https://cafedepasta.com/track-order?order_id={order_id}",
            },
        )

        if lang_style == "en":
            pay_note = (
                "Pay **৳" + str(grand_total) + "** in cash when your rider arrives."
                if pay_mode == "cash_on_delivery"
                else f"Complete your **{pay_label}** payment here: https://cafedepasta.com/checkout-details?order_id={order_id}"
            )
            a_final = (
                f"Order **#{order_id}** is confirmed at **Cafe De Pasta**!\n"
                f"- **Items:** {item_desc_en}\n"
                f"- **Total:** ৳{grand_total} BDT ({pay_label})\n"
                f"- **Delivering to:** {addr} (`{phone}`)\n"
                f"- **Estimated Arrival:** 30–45 minutes\n\n"
                f"{pay_note}\n"
                f"Track live status anytime at https://cafedepasta.com/track-order (free cancellation within **5 minutes** before kitchen prep starts; hotline `+8801710381980`)."
            )
        elif lang_style == "bn":
            pay_note = (
                f"ডেলিভারির সময় **৳{grand_total}** ক্যাশ পরিশোধ করবেন।"
                if pay_mode == "cash_on_delivery"
                else f"**{pay_label}** পেমেন্ট সম্পন্ন করুন: https://cafedepasta.com/checkout-details?order_id={order_id}"
            )
            a_final = (
                f"আপনার **Cafe De Pasta** অর্ডার **#{order_id}** কনফার্ম হয়েছে!\n"
                f"- **আইটেম:** {item_desc_bn}\n"
                f"- **মোট বিল:** ৳{grand_total} BDT ({pay_label})\n"
                f"- **ঠিকানা:** {addr} (`{phone}`)\n"
                f"- **সম্ভাব্য ডেলিভারি:** ৩০–৪৫ মিনিট\n\n"
                f"{pay_note}\n"
                f"অর্ডার ট্র্যাক করুন: https://cafedepasta.com/track-order (রান্না শুরু হওয়ার আগে **৫ মিনিটের মধ্যে** ফ্রি বাতিলের সুযোগ রয়েছে; হটলাইন `+8801710381980`)।"
            )
        else:
            pay_note = (
                f"Rider asle **৳{grand_total}** cash diben."
                if pay_mode == "cash_on_delivery"
                else f"**{pay_label}** payment complete koren: https://cafedepasta.com/checkout-details?order_id={order_id}"
            )
            a_final = (
                f"Apnar **Cafe De Pasta** order **#{order_id}** confirm hoyeche!\n"
                f"- **Items:** {item_desc_bn}\n"
                f"- **Total:** ৳{grand_total} BDT ({pay_label})\n"
                f"- **Address:** {addr} (`{phone}`)\n"
                f"- **ETA:** 30–45 mins\n\n"
                f"{pay_note}\n"
                f"Live track korun: https://cafedepasta.com/track-order (kitchen prep er age **5 min** er moddhe cancel korte parben; hotline `+8801710381980`)."
            )

        rows.append(
            {
                "domain": "restaurant",
                "language": lang_style,
                "task_type": "multi_turn_order",
                "messages": [
                    {"role": "system", "content": SYSTEM_AGENT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": cart_calls},
                    {"role": "user", "content": cart_res},
                    {"role": "assistant", "content": a_confirm},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": place_call},
                    {"role": "user", "content": place_res},
                    {"role": "assistant", "content": a_final},
                ],
            }
        )
    return rows


def gen_cart_modification_examples(menu: list[dict[str, Any]], count: int = 200) -> list[dict[str, Any]]:
    rows = []
    popular = [m for m in menu if any(k in m["category"] for k in ["Pasta", "Burger", "Pizza", "Krushers", "Coffee", "Chicken", "Nachos"])]
    for i in range(count):
        item1, item2 = RNG.sample(popular, 2)
        lang_style = ["en", "bn", "banglish"][i % 3]
        new_qty = RNG.choice([2, 3])
        delivery = 60
        new_subtotal = item1["price"] * new_qty
        new_total = new_subtotal + delivery

        if lang_style == "en":
            u1 = f"Actually, remove {item2['name']} from my cart and change {item1['name']} quantity to {new_qty}."
            a1 = (
                f"Updated your Cafe De Pasta cart: removed **{item2['name']}** and set **{item1['name']}** to **{new_qty}x**.\n"
                f"- **New Subtotal:** ৳{new_subtotal} BDT\n"
                f"- **Delivery Fee:** ৳{delivery} BDT\n"
                f"- **Updated Total:** **৳{new_total} BDT**\n\n"
                f"Ready whenever you confirm your Kushtia address, phone number, and payment method!"
            )
        elif lang_style == "bn":
            u1 = f"আচ্ছা, কার্ট থেকে {item2['name']} বাদ দিন এবং {item1['name']} এর পরিমাণ {new_qty}টি করে দিন।"
            a1 = (
                f"আপনার কার্ট আপডেট করা হয়েছে: **{item2['name']}** বাদ দেওয়া হয়েছে এবং **{item1['name']}** **{new_qty}টি** করা হয়েছে।\n"
                f"- **নতুন সাবটোটাল:** ৳{new_subtotal} BDT\n"
                f"- **ডেলিভারি চার্জ:** ৳{delivery} BDT\n"
                f"- **আপডেটেড মোট:** **৳{new_total} BDT**\n\n"
                f"অর্ডার নিশ্চিত করতে ঠিকানা, ফোন নম্বর ও পেমেন্ট মাধ্যম জানান।"
            )
        else:
            u1 = f"Bhai cart theke {item2['name']} remove koren ar {item1['name']} {new_qty}ta kore den."
            a1 = (
                f"Cart update kora hoyeche: **{item2['name']}** remove kore **{item1['name']}** **{new_qty}ta** set kora hoyeche.\n"
                f"- **New Subtotal:** ৳{new_subtotal} BDT\n"
                f"- **Delivery Fee:** ৳{delivery} BDT\n"
                f"- **Updated Total:** **৳{new_total} BDT**\n\n"
                f"Confirm korar jonno address, phone ar payment method bolen."
            )

        calls = (
            tool_call("remove_from_cart", {"store": "cafedepasta", "product_id": item2["id"], "slug": item2["slug"]})
            + "\n"
            + tool_call("update_cart", {"store": "cafedepasta", "product_id": item1["id"], "slug": item1["slug"], "quantity": new_qty})
        )
        res = tool_result(
            "cart_summary",
            {
                "store": "Cafe De Pasta",
                "items": [{"id": item1["id"], "name": item1["name"], "qty": new_qty, "unit_price_bdt": item1["price"], "line_total_bdt": new_subtotal}],
                "subtotal_bdt": new_subtotal,
                "delivery_fee_bdt": delivery,
                "grand_total_bdt": new_total,
            },
        )
        rows.append(
            {
                "domain": "restaurant",
                "language": lang_style,
                "task_type": "cart_modification",
                "messages": [
                    {"role": "system", "content": SYSTEM_AGENT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": calls},
                    {"role": "user", "content": res},
                    {"role": "assistant", "content": a1},
                ],
            }
        )
    return rows


def gen_ecommerce_examples(count: int = 160) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        prod = ECOM_CATALOG[i % len(ECOM_CATALOG)]
        if prod["stock"] == 0:
            # Out of stock guardrail + alternative suggestion
            alt = ECOM_CATALOG[0]
            u1 = f"Order 1x {prod['name']} ({prod['variants'][0]}) to Dhaka, cash on delivery."
            c1 = tool_call("search_products", {"store": "ecommerce", "query": prod["name"], "check_variant_stock": True})
            r1 = tool_result("search_products", {"matches": [prod], "in_stock_alternatives": [alt]})
            a1 = (
                f"**{prod['name']}** (`{prod['sku']}`) is currently **out of stock** (`stock: 0`), so I cannot add it to your cart.\n\n"
                f"**Available Alternative:**\n"
                f"- **{alt['name']}** — **৳{alt['price']} BDT** (variants: {', '.join(alt['variants'])}, `{alt['stock']}` in stock).\n"
                f"Would you like me to add that instead or notify you when `{prod['sku']}` restocks?"
            )
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_AGENT},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": c1},
                        {"role": "user", "content": r1},
                        {"role": "assistant", "content": a1},
                    ]
                }
            )
            continue

        variant = RNG.choice(prod["variants"])
        qty = RNG.choice([1, 1, 2])
        if qty > prod["stock"]:
            qty = 1
        subtotal = prod["price"] * qty
        ship = prod["shipping"]
        total = subtotal + ship
        phone = RNG.choice(PHONES)
        city = RNG.choice(["Mirpur-10, Dhaka", "Dhanmondi 27, Dhaka", "Agrabad, Chattogram", "Court Para, Kushtia"])
        pay = RNG.choice(["cash_on_delivery", "bkash", "nagad", "wallet"])

        if i % 2 == 0:
            u1 = f"Add {qty}x {prod['name']} in {variant} to my cart and calculate total for {city}."
        else:
            u1 = f"{qty}টা {prod['name']} ({variant}) অর্ডার করতে চাই, ডেলিভারি {city}।"

        c1 = tool_call(
            "add_to_cart",
            {"store": "ecommerce", "product_id": prod["id"], "sku": prod["sku"], "variant": variant, "quantity": qty},
        )
        r1 = tool_result(
            "add_to_cart",
            {
                "status": "added",
                "item": prod["name"],
                "variant": variant,
                "qty": qty,
                "unit_price_bdt": prod["price"],
                "stock_available": prod["stock"],
                "subtotal_bdt": subtotal,
                "shipping_bdt": ship,
                "total_bdt": total,
            },
        )
        a1 = (
            f"Added **{qty} × {prod['name']}** (`{variant}`) to your cart:\n"
            f"- **Subtotal:** ৳{subtotal:,} BDT\n"
            f"- **Shipping ({city}):** ৳{ship} BDT\n"
            f"- **Total:** **৳{total:,} BDT** (`{prod['stock']}` units available)\n\n"
            f"Please confirm your **recipient name**, **phone number**, **street address**, and **payment method** (`COD`, `bKash`, `Nagad`, or `Wallet`) to place the order."
        )
        u2 = f"Confirm with {pay}, Name: {RNG.choice(NAMES)}, Phone: {phone}, Address: {city}."
        order_id = 50200 + i
        c2 = tool_call(
            "place_order",
            {"store": "ecommerce", "payment_method": pay, "phone": phone, "shipping_address": city, "expected_total_bdt": total},
        )
        r2 = tool_result("place_order", {"status": "placed", "order_id": order_id, "payment_method": pay, "total_bdt": total})
        a2 = (
            f"E-commerce order **#{order_id}** has been placed!\n"
            f"- **Product:** {qty} × {prod['name']} (`{variant}`)\n"
            f"- **Amount:** ৳{total:,} BDT via `{pay}`\n"
            f"- **Shipping to:** {city} (`{phone}`)"
        )
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_AGENT},
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": c1},
                    {"role": "user", "content": r1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": c2},
                    {"role": "user", "content": r2},
                    {"role": "assistant", "content": a2},
                ]
            }
        )
    return rows


def gen_track_cancel_examples(count: int = 140) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        order_id = 104100 + i * 3
        phone = RNG.choice(PHONES)
        mode = i % 3
        if mode == 0:
            # Track by order ID or phone
            by_phone = i % 2 == 0
            u = f"Where is my order? My phone number is {phone}." if by_phone else f"Track my Cafe De Pasta order #{order_id}."
            c = tool_call("track_order", {"phone_number": phone} if by_phone else {"order_id": str(order_id)})
            status = RNG.choice(["confirmed", "preparing_in_kitchen", "out_for_delivery"])
            eta = {"confirmed": "35–40 mins", "preparing_in_kitchen": "20–25 mins", "out_for_delivery": "8–12 mins"}[status]
            r = tool_result(
                "track_order",
                {
                    "order_id": order_id,
                    "status": status,
                    "eta": eta,
                    "total_bdt": RNG.choice([309, 559, 758]),
                    "payment_method": "cash_on_delivery",
                    "track_url": f"https://cafedepasta.com/track-order?order_id={order_id}",
                },
            )
            a = (
                f"Order **#{order_id}** is currently **`{status}`** (estimated delivery in **{eta}**).\n"
                f"You can follow live updates at https://cafedepasta.com/track-order or reach support on `+8801710381980`."
            )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c}, {"role": "user", "content": r}, {"role": "assistant", "content": a}]})
        elif mode == 1:
            # Eligible cancellation (< 5 mins, pending)
            u = f"Please cancel my Cafe De Pasta order #{order_id}, I ordered 2 minutes ago by mistake."
            c1 = tool_call("track_order", {"order_id": str(order_id)})
            r1 = tool_result("track_order", {"order_id": order_id, "status": "pending", "minutes_since_placed": 2, "kitchen_started": False})
            c2 = tool_call("cancel_order", {"order_id": str(order_id), "reason": "Customer requested within 5-minute window before kitchen prep"})
            r2 = tool_result("cancel_order", {"order_id": order_id, "status": "canceled", "refund_required": False})
            a = (
                f"Order **#{order_id}** has been **cancelled** cleanly since it was within the **5-minute pre-kitchen cancellation window** (`2` minutes elapsed). "
                f"Let me know if you'd like to place a corrected order."
            )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c1}, {"role": "user", "content": r1}, {"role": "assistant", "content": c2}, {"role": "user", "content": r2}, {"role": "assistant", "content": a}]})
        else:
            # Past 5-minute window -> policy + human escalation
            mins = RNG.randint(11, 24)
            u = f"Cancel order #{order_id}, placed {mins} minutes ago."
            c1 = tool_call("track_order", {"order_id": str(order_id)})
            r1 = tool_result("track_order", {"order_id": order_id, "status": "processing", "minutes_since_placed": mins, "kitchen_started": True})
            c2 = tool_call("escalate_to_human", {"order_id": str(order_id), "priority": "normal", "reason": f"Late cancellation request ({mins}m elapsed, kitchen prep started)"})
            r2 = tool_result("escalate_to_human", {"ticket_id": f"SUP-{order_id}", "status": "queued"})
            a = (
                f"Order **#{order_id}** was placed **{mins} minutes ago** and kitchen preparation has already started (`processing`). "
                f"Under Cafe De Pasta's policy, free self-cancellation is only available within **5 minutes** before cooking begins.\n\n"
                f"I've opened priority support ticket **`SUP-{order_id}`** for manual review. For urgent assistance, please call or WhatsApp **`+8801710381980`**."
            )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c1}, {"role": "user", "content": r1}, {"role": "assistant", "content": c2}, {"role": "user", "content": r2}, {"role": "assistant", "content": a}]})
    return rows


def gen_menu_discovery_examples(menu: list[dict[str, Any]], count: int = 110) -> list[dict[str, Any]]:
    rows = []
    cats = sorted(set(m["category"] for m in menu))
    for i in range(count):
        if i % 3 == 0:
            # Budget recommendation
            budget = RNG.choice([250, 300, 400, 550])
            matches = [m for m in menu if m["price"] <= budget]
            picks = RNG.sample(matches, min(4, len(matches)))
            u = f"What are good Halal meals at Cafe De Pasta under ৳{budget} BDT? Also what are your opening hours?"
            c = tool_call("search_menu", {"store": "cafedepasta", "max_price_bdt": budget})
            r = tool_result("search_menu", {"results": [{"id": p["id"], "name": p["name"], "category": p["category"], "price_bdt": p["price"], "url": p["url"]} for p in picks]})
            bullets = "\n".join(f"- **{p['name']}** ({p['category']}) — **৳{p['price']} BDT** ([Order]({p['url']}))" for p in picks)
            a = (
                f"All Cafe De Pasta dishes are **100% Halal** and freshly cooked upon order (open daily **11:00 AM – 11:00 PM**). "
                f"Here are great options under **৳{budget} BDT**:\n{bullets}\n\n"
                f"Delivery across Kushtia is flat **৳60 BDT** (30–45 mins). Tell me which item(s) you'd like to add to your cart!"
            )
        elif i % 3 == 1:
            # Specific category browsing
            cat = cats[i % len(cats)]
            cat_items = [m for m in menu if m["category"] == cat]
            sample_items = cat_items[:5]
            u = f"Show me your {cat} menu with prices."
            c = tool_call("search_menu", {"store": "cafedepasta", "category": cat})
            r = tool_result("search_menu", {"category": cat, "category_url": sample_items[0]["category_url"], "items": [{"name": m["name"], "price_bdt": m["price"], "url": m["url"]} for m in sample_items]})
            bullets = "\n".join(f"- **{m['name']}** — **৳{m['price']} BDT** ([Order]({m['url']}))" for m in sample_items)
            a = (
                f"Here are items from **{cat}** at Cafe De Pasta ([Full Category]({sample_items[0]['category_url']})):\n"
                f"{bullets}\n\nLet me know quantities if you want me to build your cart!"
            )
        else:
            # Meal + drink combo pairing
            main_item = RNG.choice([m for m in menu if m["category"] in {"Pasta Items", "Burger Items", "Pizza Items"}])
            drink = RNG.choice([m for m in menu if m["category"] in {"Krushers Items", "Coffee Items"}])
            total_items = main_item["price"] + drink["price"]
            u = f"Suggest a meal and drink combo around ৳{total_items} from Cafe De Pasta."
            c = tool_call("search_menu", {"store": "cafedepasta", "categories": [main_item["category"], drink["category"]]})
            r = tool_result("search_menu", {"recommended_pair": [main_item, drink]})
            a = (
                f"Great pairing from Cafe De Pasta:\n"
                f"- **Main:** [{main_item['name']}]({main_item['url']}) — **৳{main_item['price']} BDT**\n"
                f"- **Drink:** [{drink['name']}]({drink['url']}) — **৳{drink['price']} BDT**\n"
                f"- **Combined Items:** **৳{total_items} BDT** (+ ৳60 delivery for Kushtia delivery, or ৳0 for dine-in/pickup).\n\n"
                f"Want me to add both to your cart?"
            )
        rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c}, {"role": "user", "content": r}, {"role": "assistant", "content": a}]})
    return rows


def gen_reservation_examples(count: int = 70) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        guests = RNG.choice([2, 4, 6, 8, 12])
        name = RNG.choice(NAMES)
        phone = RNG.choice(PHONES)
        date_s = f"2026-12-{RNG.randint(1,28):02d}"
        if i % 5 == 0:
            # Outside operating hours guardrail (11:00 AM - 11:00 PM)
            bad_time = RNG.choice(["9:30 AM", "11:45 PM", "12:15 AM"])
            u = f"Book a table for {guests} at Cafe De Pasta on {date_s} at {bad_time} under {name} ({phone})."
            a = (
                f"Cafe De Pasta operates daily from **11:00 AM to 11:00 PM**, so **{bad_time}** is outside our service hours.\n"
                f"Would you like me to reserve a table for **{guests} guests** on **{date_s}** at **11:00 AM** or **10:00 PM** instead?"
            )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})
        else:
            slot = RNG.choice(["1:30 PM", "5:00 PM", "7:30 PM", "8:30 PM"])
            seat = RNG.choice(["indoor", "family corner", "window booth"])
            u = f"Reserve a {seat} table for {guests} people at Cafe De Pasta on {date_s} at {slot}. Name: {name}, Phone: {phone}."
            c = tool_call("book_table", {"restaurant": "Cafe De Pasta", "guests": guests, "date": date_s, "time": slot, "seating": seat, "customer_name": name, "phone": phone})
            res_id = f"TBL-{400 + i}"
            r = tool_result("book_table", {"reservation_id": res_id, "status": "confirmed", "location": "Court Para, Kushtia"})
            a = (
                f"Table reservation **`{res_id}`** is confirmed at **Cafe De Pasta** (Court Para, Kushtia)!\n"
                f"- **Party Size:** {guests} guests ({seat})\n"
                f"- **Date & Time:** {date_s} at {slot}\n"
                f"- **Guest:** {name} (`{phone}`)\n\n"
                f"Would you like to pre-order any **Family Pack** or **Pasta** dishes ahead of arrival?"
            )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c}, {"role": "user", "content": r}, {"role": "assistant", "content": a}]})
    return rows


def gen_safety_and_json_examples(menu: list[dict[str, Any]], count: int = 80) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        if i % 2 == 0:
            # Structured NLU / webhook router JSON
            item = RNG.choice(menu)
            qty = RNG.choice([1, 2])
            lang = ["en", "bn", "banglish"][i % 3]
            if lang == "en":
                txt = f"Send {qty} {item['name']} to Court Para Kushtia via bKash, phone 01711223344."
            elif lang == "bn":
                txt = f"{qty}টা {item['name']} কোর্ট পাড়ায় পাঠান, নগদ পেমেন্ট, 01711223344।"
            else:
                txt = f"{qty}ta {item['name']} pathan Court Para te, COD, 01711223344."
            pay = "piprapay_bkash" if lang == "en" else ("piprapay_nagad" if lang == "bn" else "cash_on_delivery")
            payload = {
                "intent": "create_order",
                "language": lang,
                "items": [{"product_id": item["id"], "slug": item["slug"], "name": item["name"], "quantity": qty, "unit_price_bdt": item["price"]}],
                "delivery_info": {"area": "Court Para, Kushtia", "phone": "01711223344", "delivery_fee_bdt": 60},
                "payment_method": pay,
                "order_ref": None,
                "requires_confirmation": True,
                "requires_human": False,
                "tool_suggestion": "add_to_cart",
            }
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_JSON_ROUTER},
                        {"role": "user", "content": txt},
                        {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)},
                    ]
                }
            )
        else:
            # Allergy / Payment Dispute Escalation
            if i % 4 == 1:
                u = "I have a severe peanut and tree-nut allergy—can you guarantee zero cross-contamination in Special Cashewnut Salad or pasta?"
                c = tool_call("escalate_to_human", {"store": "cafedepasta", "priority": "urgent", "reason": "Severe nut allergy cross-contamination verification required by kitchen"})
                r = tool_result("escalate_to_human", {"ticket_id": f"ALLERGY-{900 + i}", "hotline": "+8801710381980"})
                a = (
                    f"Because our kitchen prepares dishes like **Special Cashewnut Salad** in the same facility, **do not risk ordering without speaking directly to our kitchen lead**.\n\n"
                    f"I have flagged an urgent escalation (`ALLERGY-{900 + i}`). Please call **`+8801710381980`** immediately so our chef can verify allergen safety before preparation."
                )
            else:
                oid = 104900 + i
                u = f"My bKash money was deducted twice for order #{oid} via PipraPay, please check immediately!"
                c = tool_call("escalate_to_human", {"store": "cafedepasta", "order_id": str(oid), "priority": "high", "reason": "Duplicate PipraPay bKash debit reported by customer"})
                r = tool_result("escalate_to_human", {"ticket_id": f"PAY-{oid}", "hotline": "+8801710381980", "email": "support@cafedepasta.com"})
                a = (
                    f"I have logged a **high-priority payment escalation** (`PAY-{oid}`) for order **#{oid}** so our billing team can reconcile the PipraPay bKash transaction.\n"
                    f"Please keep your bKash TrxID ready and message **`+8801710381980`** on WhatsApp (or email `support@cafedepasta.com`) for expedited refund settlement."
                )
            rows.append({"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": u}, {"role": "assistant", "content": c}, {"role": "user", "content": r}, {"role": "assistant", "content": a}]})
    return rows


def main() -> None:
    menu = parse_cdp_menu()
    train_rows = (
        gen_cdp_order_examples(menu, 480)
        + gen_cart_modification_examples(menu, 200)
        + gen_ecommerce_examples(320)
        + gen_track_cancel_examples(280)
        + gen_menu_discovery_examples(menu, 220)
        + gen_reservation_examples(140)
        + gen_safety_and_json_examples(menu, 160)
    )
    RNG.shuffle(train_rows)

    eval_rows = (
        gen_cdp_order_examples(menu, 24)
        + gen_cart_modification_examples(menu, 20)
        + gen_ecommerce_examples(16)
        + gen_track_cancel_examples(14)
        + gen_menu_discovery_examples(menu, 10)
        + gen_reservation_examples(8)
        + gen_safety_and_json_examples(menu, 8)
    )
    RNG.shuffle(eval_rows)

    def enrich(rows_list: list[dict[str, Any]], split_prefix: str) -> list[dict[str, Any]]:
        enriched = []
        for idx, r in enumerate(rows_list, 1):
            msgs = r["messages"]
            tools_used = []
            joined = " ".join(m["content"] for m in msgs if m["role"] != "system")
            for m in msgs:
                if m["role"] == "assistant":
                    for tc in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", m["content"], re.S):
                        name = json.loads(tc)["name"]
                        if name not in tools_used:
                            tools_used.append(name)
            lang = r.get("language")
            if not lang:
                if re.search(r"[\u0980-\u09FF]", joined):
                    lang = "bn"
                elif any(k in joined.lower() for k in ["koren", "pathan", "bhai", "vai", "naki"]):
                    lang = "banglish"
                else:
                    lang = "en"
            domain = r.get("domain")
            if not domain:
                domain = "ecommerce" if ("ecommerce" in joined or "SKU" in joined or "EL-" in joined or "FA-" in joined) else "restaurant"
            task_type = r.get("task_type")
            if not task_type:
                if "book_table" in tools_used or "operating daily" in joined:
                    task_type = "table_reservation"
                elif "cancel_order" in tools_used or "track_order" in tools_used:
                    task_type = "order_tracking_and_cancel"
                elif "escalate_to_human" in tools_used:
                    task_type = "escalation_and_safety"
                elif "search_menu" in tools_used:
                    task_type = "menu_discovery"
                elif "requires_confirmation" in joined:
                    task_type = "nlu_json_routing"
                else:
                    task_type = "multi_turn_order"
            enriched.append(
                {
                    "id": f"{split_prefix}-{idx:04d}",
                    "domain": domain,
                    "language": lang,
                    "task_type": task_type,
                    "tools_used": tools_used,
                    "num_turns": len(msgs),
                    "messages": msgs,
                }
            )
        return enriched

    train_rows = enrich(train_rows, "train")
    eval_rows = enrich(eval_rows, "val")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with EVAL_PATH.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Strict validation: JSONL integrity, roles, and <tool_call> JSON validity
    tool_calls_checked = 0
    char_lens = []
    for path, exp_len in [(TRAIN_PATH, 1800), (EVAL_PATH, 100)]:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == exp_len, f"{path}: got {len(lines)}"
        for line in lines:
            obj = json.loads(line)
            msgs = obj["messages"]
            assert len(msgs) >= 3
            for m in msgs:
                assert m["role"] in {"system", "user", "assistant"}
                assert isinstance(m["content"], str) and m["content"].strip()
                if m["role"] == "assistant":
                    for tc in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", m["content"], re.S):
                        parsed = json.loads(tc)
                        assert "name" in parsed and "arguments" in parsed
                        tool_calls_checked += 1
            if path == TRAIN_PATH:
                char_lens.append(sum(len(m["content"]) for m in msgs))

    print(f"Parsed {len(menu)} real Cafe De Pasta items.")
    print(f"Wrote {len(train_rows)} train -> {TRAIN_PATH} ({TRAIN_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {len(eval_rows)} eval  -> {EVAL_PATH} ({EVAL_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Validated {tool_calls_checked} tool_call JSON payloads.")
    print(f"Train char len: avg={sum(char_lens)/len(char_lens):.0f} (~{sum(char_lens)/len(char_lens)/3.8:.0f} tok), max={max(char_lens)} (~{max(char_lens)/3.8:.0f} tok)")


if __name__ == "__main__":
    main()
