#!/usr/bin/env python3
"""
generate_reasoning_data.py

Generates synthetic reasoning datasets for:
1. Model H (Hindi) — Devanagari script
2. Model L (Assamese) — Bengali-Assamese script

Covers 3 core reasoning categories:
- Category 1: Transitive 3-Entity Ordering (A > B, B > C => extremes / relative position)
- Category 2: Numeric Attribute Comparisons (heights, ages, prices, quantities)
- Category 3: Multi-hop Chained Inequalities (A > B, B > C => relation between A and C)

Features strict anti-leakage splits:
- Training and validation sets share one pool of entities.
- Test set uses completely disjoint, held-out entity names and unseen object configurations.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Fix seeds for exact reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ==============================================================================
# 1. HINDI DATASET VOCABULARY & TEMPLATES
# ==============================================================================

HINDI_TRAIN_NAMES = [
    "राहुल", "अमित", "प्रिया", "रोहन", "नेहा", "विकास", "पूजा", "सुरेश",
    "कविता", "मनीष", "अंजली", "सुनील", "सीमा", "दीपक", "वर्षा", "राजेश",
    "आरती", "संजय", "मीना", "अजय", "सुमन", "गौरव", "श्वेता", "पंकज",
    "दिव्या", "कमल", "भावना", "आनंद", "किरण", "विवेक"
]

HINDI_TEST_NAMES = [
    "आरव", "तन्वी", "शौर्य", "अनन्या", "ईशान", "दिया", "कबीर", "मायरा",
    "अद्वैत", "सान्वी", "रुद्र", "तारा", "विहान", "इशानी", "अयांश"
]

HINDI_TRAIN_OBJECTS = [
    ("किताब", "स्त्रीलिंग"), ("कलम", "स्त्रीलिंग"), ("बैग", "पुल्लिंग"),
    ("मेज", "स्त्रीलिंग"), ("कुर्सी", "स्त्रीलिंग"), ("घड़ी", "स्त्रीलिंग"),
    ("मोबाइल", "पुल्लिंग"), ("लैपटॉप", "पुल्लिंग"), ("साइकिल", "स्त्रीलिंग"),
    ("बस्ता", "पुल्लिंग"), ("कार", "स्त्रीलिंग"), ("गेंद", "स्त्रीलिंग")
]

HINDI_TEST_OBJECTS = [
    ("छाता", "पुल्लिंग"), ("बोतल", "स्त्रीलिंग"), ("कैमरा", "पुल्लिंग"),
    ("संदूक", "पुल्लिंग"), ("खिलौना", "पुल्लिंग"), ("घड़ा", "पुल्लिंग"),
    ("पंखा", "पुल्लिंग"), ("दर्पण", "पुल्लिंग")
]

# Hindi Relations for Category 1 (Transitive Ordering)
HINDI_ORDER_ATTRIBUTES = [
    {
        "attr": "ऊंचाई",
        "comp_high": "से अधिक लंबा है",
        "comp_low": "से छोटा है",
        "q_high": "सबसे लंबा कौन है?",
        "q_low": "सबसे छोटा कौन है?",
    },
    {
        "attr": "वजन",
        "comp_high": "से अधिक भारी है",
        "comp_low": "से हल्का है",
        "q_high": "सबसे भारी कौन है?",
        "q_low": "सबसे हल्का कौन है?",
    },
    {
        "attr": "आयु",
        "comp_high": "की आयु {other} से अधिक है",
        "comp_low": "की आयु {other} से कम है",
        "q_high": "सबसे बड़ा कौन है?",
        "q_low": "सबसे छोटा कौन है?",
    },
    {
        "attr": "गति",
        "comp_high": "से तेज़ दौड़ता है",
        "comp_low": "से धीमा दौड़ता है",
        "q_high": "सबसे तेज़ कौन है?",
        "q_low": "सबसे धीमा कौन है?",
    },
    {
        "attr": "बुद्धि",
        "comp_high": "से अधिक होशियार है",
        "comp_low": "से कम होशियार है",
        "q_high": "सबसे होशियार कौन है?",
        "q_low": "सबसे कम होशियार कौन है?",
    },
]

# Hindi Templates for Category 2 (Numeric Attributes)
HINDI_NUMERIC_SPECS = [
    {
        "type": "मूल्य",
        "unit": "रुपये",
        "entity_type": "object",
        "attr_name": "कीमत",
        "q_more": "कौन सी वस्तु अधिक महंगी है?",
        "q_less": "कौन सी वस्तु सस्ती है?",
    },
    {
        "type": "ऊंचाई",
        "unit": "सेमी",
        "entity_type": "person",
        "attr_name": "ऊंचाई",
        "q_more": "कौन अधिक लंबा है?",
        "q_less": "कौन छोटा है?",
    },
    {
        "type": "आयु",
        "unit": "वर्ष",
        "entity_type": "person",
        "attr_name": "आयु",
        "q_more": "किसकी आयु अधिक है?",
        "q_less": "किसकी आयु कम है?",
    },
    {
        "type": "संख्या",
        "unit": "पुस्तकें",
        "entity_type": "person",
        "attr_name": "पुस्तकों की संख्या",
        "q_more": "किसके पास अधिक पुस्तकें हैं?",
        "q_less": "किसके पास कम पुस्तकें हैं?",
    },
]


# ==============================================================================
# 2. ASSAMESE DATASET VOCABULARY & TEMPLATES
# ==============================================================================

ASSAMESE_TRAIN_NAMES = [
    "ৰাহুল", "বিক্ৰম", "প্ৰিয়া", "পল্লৱ", "অনামিকা", "মানস", "দীপাংকৰ", "ৰশ্মি",
    "ভাস্কৰ", "জাহ্নৱী", "নিবিড়", "স্মিতা", "প্ৰাঞ্জল", "বৰ্ণালী", "কৌশিক", "ৰিমলী",
    "হিমাংশু", "ববিতা", "পংকজ", "সঙ্গীতা", "উৎপল", "মৃদুলা", "তপন", "ৰূপালী",
    "ধ্ৰুৱ", "মৌচুমী", "অভিজিৎ", "গীতাঞ্জলি", "নয়ন", "পূৰবী"
]

ASSAMESE_TEST_NAMES = [
    "আৰভ", "তনভী", "সৌৰভ", "অনন্যা", "ঈশান", "দিয়া", "অৰ্ণৱ", "ময়ূৰী",
    "অদ্বৈত", "সানভী", "ৰুদ্ৰ", "তাৰা", "বিহান", "ঈশানী", "আয়াংশ"
]

ASSAMESE_TRAIN_OBJECTS = [
    ("কিতাপ", "বস্তু"), ("কলম", "বস্তু"), ("বেগ", "বস্তু"),
    ("মেজ", "বস্তু"), ("চকী", "বস্তু"), ("ঘড়ী", "বস্তু"),
    ("ম'বাইল", "বস্তু"), ("লেপটপ", "বস্তু"), ("চাইকেল", "বস্তু"),
    ("মোনা", "বস্তু"), ("গাড়ী", "বস্তু"), ("বল", "বস্তু")
]

ASSAMESE_TEST_OBJECTS = [
    ("ছাতি", "বস্তু"), ("বটল", "বস্তু"), ("কেমেৰা", "বস্তু"),
    ("বাকচ", "বস্তু"), ("পুতলা", "বস্তু"), ("কলহ", "বস্তু"),
    ("পাংখা", "বস্তু"), ("দাপোণ", "বস্তু")
]

# Assamese Relations for Category 1 (Transitive Ordering)
ASSAMESE_ORDER_ATTRIBUTES = [
    {
        "attr": "উচ্চতা",
        "comp_high": "তকৈ ওখ",
        "comp_low": "তকৈ চাপৰ",
        "q_high": "আটাইতকৈ ওখ কোন?",
        "q_low": "আটাইতকৈ চাপৰ কোন?",
    },
    {
        "attr": "ওজন",
        "comp_high": "তকৈ গধুৰ",
        "comp_low": "তকৈ পাতল",
        "q_high": "আটাইতকৈ গধুৰ কোন?",
        "q_low": "আটাইতকৈ পাতল কোন?",
    },
    {
        "attr": "বয়স",
        "comp_high": "ৰ বয়স {other}তকৈ বেছি",
        "comp_low": "ৰ বয়স {other}তকৈ কম",
        "q_high": "আটাইতকৈ ডাঙৰ কোন?",
        "q_low": "আটাইতকৈ সৰু কোন?",
    },
    {
        "attr": "গতি",
        "comp_high": "তকৈ বেগী",
        "comp_low": "তকৈ লেহেমীয়া",
        "q_high": "আটাইতকৈ বেগী কোন?",
        "q_low": "আটাইতকৈ লেহেমীয়া কোন?",
    },
    {
        "attr": "মেধা",
        "comp_high": "তকৈ বুদ্ধিমান",
        "comp_low": "তকৈ কম বুদ্ধিমান",
        "q_high": "আটাইতকৈ বুদ্ধিমান কোন?",
        "q_low": "আটাইতকৈ কম বুদ্ধিমান কোন?",
    },
]

# Assamese Templates for Category 2 (Numeric Attributes)
ASSAMESE_NUMERIC_SPECS = [
    {
        "type": "দাম",
        "unit": "টকা",
        "entity_type": "object",
        "attr_name": "দাম",
        "q_more": "কোনটো অধিক ব্যয়বহুল?",
        "q_less": "কোনটো কম দামী?",
    },
    {
        "type": "উচ্চতা",
        "unit": "ছেন্টিমিটাৰ",
        "entity_type": "person",
        "attr_name": "উচ্চতা",
        "q_more": "কোন বেছি ওখ?",
        "q_less": "কোন চাপৰ?",
    },
    {
        "type": "বয়স",
        "unit": "বছৰ",
        "entity_type": "person",
        "attr_name": "বয়স",
        "q_more": "কাৰ বয়স বেছি?",
        "q_less": "কাৰ বয়স কম?",
    },
    {
        "type": "সংখ্যা",
        "unit": "খন কিতাপ",
        "entity_type": "person",
        "attr_name": "কিতাপৰ সংখ্যা",
        "q_more": "কাৰ ওচৰত বেছি কিতাপ আছে?",
        "q_less": "কাৰ ওচৰত কম কিতাপ আছে?",
    },
]


# ==============================================================================
# 3. SAMPLE GENERATORS
# ==============================================================================

def generate_hindi_transitive_sample(is_test: bool = False) -> Dict[str, Any]:
    names_pool = HINDI_TEST_NAMES if is_test else HINDI_TRAIN_NAMES
    a, b, c = random.sample(names_pool, 3)
    attr = random.choice(HINDI_ORDER_ATTRIBUTES)

    # Ordering: a > b > c
    # Premise 1: a vs b
    if "{other}" in attr["comp_high"]:
        p1 = f"{a} {attr['comp_high'].format(other=b)}।"
        p2 = f"{b} {attr['comp_high'].format(other=c)}।"
    else:
        p1 = f"{a} {b} {attr['comp_high']}।"
        p2 = f"{b} {c} {attr['comp_high']}।"

    # Premise order can vary
    premises = [p1, p2]
    if random.random() < 0.5:
        premises.reverse()
    context = f"तथ्य: {' '.join(premises)}"

    # Question: highest or lowest
    if random.random() < 0.5:
        question = f"प्रश्न: {attr['q_high']}"
        answer = a
    else:
        question = f"प्रश्न: {attr['q_low']}"
        answer = c

    full_prompt = f"{context} {question} उत्तर:"
    return {
        "category": "transitive_ordering",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


def generate_hindi_numeric_sample(is_test: bool = False) -> Dict[str, Any]:
    spec = random.choice(HINDI_NUMERIC_SPECS)
    if spec["entity_type"] == "person":
        pool = HINDI_TEST_NAMES if is_test else HINDI_TRAIN_NAMES
        e1, e2 = random.sample(pool, 2)
    else:
        pool = HINDI_TEST_OBJECTS if is_test else HINDI_TRAIN_OBJECTS
        e1_info, e2_info = random.sample(pool, 2)
        e1, e2 = e1_info[0], e2_info[0]

    # Generate values
    if spec["type"] == "मूल्य":
        v1 = random.randint(10, 500) * 10
        v2 = random.randint(10, 500) * 10
        while v1 == v2:
            v2 = random.randint(10, 500) * 10
        context = f"तथ्य: {e1} का मूल्य ₹{v1} है और {e2} का मूल्य ₹{v2} है।"
    elif spec["type"] == "ऊंचाई":
        v1 = random.randint(140, 195)
        v2 = random.randint(140, 195)
        while v1 == v2:
            v2 = random.randint(140, 195)
        context = f"तथ्य: {e1} की ऊंचाई {v1} सेमी है और {e2} की ऊंचाई {v2} सेमी है।"
    elif spec["type"] == "आयु":
        v1 = random.randint(12, 70)
        v2 = random.randint(12, 70)
        while v1 == v2:
            v2 = random.randint(12, 70)
        context = f"तथ्य: {e1} की आयु {v1} वर्ष है और {e2} की आयु {v2} वर्ष है।"
    else:
        v1 = random.randint(5, 100)
        v2 = random.randint(5, 100)
        while v1 == v2:
            v2 = random.randint(5, 100)
        context = f"तथ्य: {e1} के पास {v1} पुस्तकें हैं और {e2} के पास {v2} पुस्तकें हैं।"

    if random.random() < 0.5:
        question = f"प्रश्न: {spec['q_more']}"
        answer = e1 if v1 > v2 else e2
    else:
        question = f"प्रश्न: {spec['q_less']}"
        answer = e1 if v1 < v2 else e2

    full_prompt = f"{context} {question} उत्तर:"
    return {
        "category": "numeric_comparison",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


def generate_hindi_multihop_sample(is_test: bool = False) -> Dict[str, Any]:
    names_pool = HINDI_TEST_NAMES if is_test else HINDI_TRAIN_NAMES
    a, b, c = random.sample(names_pool, 3)

    # Ordering: a > b > c
    p1 = f"{a} {b} से बड़ा है।"
    p2 = f"{b} {c} से बड़ा है।"
    premises = [p1, p2]
    if random.random() < 0.5:
        premises.reverse()
    context = f"तथ्य: {' '.join(premises)}"

    query_type = random.choice(["a_greater_c", "c_greater_a", "c_smaller_a"])
    if query_type == "a_greater_c":
        question = f"प्रश्न: क्या {a} {c} से बड़ा है?"
        answer = "हाँ"
    elif query_type == "c_greater_a":
        question = f"प्रश्न: क्या {c} {a} से बड़ा है?"
        answer = "नहीं"
    else:
        question = f"प्रश्न: क्या {c} {a} से छोटा है?"
        answer = "हाँ"

    full_prompt = f"{context} {question} उत्तर:"
    return {
        "category": "multihop_inequality",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


# ------------------------------------------------------------------------------
# Assamese Generators
# ------------------------------------------------------------------------------

def generate_assamese_transitive_sample(is_test: bool = False) -> Dict[str, Any]:
    names_pool = ASSAMESE_TEST_NAMES if is_test else ASSAMESE_TRAIN_NAMES
    a, b, c = random.sample(names_pool, 3)
    attr = random.choice(ASSAMESE_ORDER_ATTRIBUTES)

    # Ordering: a > b > c
    if "{other}" in attr["comp_high"]:
        p1 = f"{a}{attr['comp_high'].format(other=b)}।"
        p2 = f"{b}{attr['comp_high'].format(other=c)}।"
    else:
        p1 = f"{a} {b}{attr['comp_high']}।"
        p2 = f"{b} {c}{attr['comp_high']}।"

    premises = [p1, p2]
    if random.random() < 0.5:
        premises.reverse()
    context = f"তথ্য: {' '.join(premises)}"

    if random.random() < 0.5:
        question = f"প্ৰশ্ন: {attr['q_high']}"
        answer = a
    else:
        question = f"প্ৰশ্ন: {attr['q_low']}"
        answer = c

    full_prompt = f"{context} {question} উত্তৰ:"
    return {
        "category": "transitive_ordering",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


def generate_assamese_numeric_sample(is_test: bool = False) -> Dict[str, Any]:
    spec = random.choice(ASSAMESE_NUMERIC_SPECS)
    if spec["entity_type"] == "person":
        pool = ASSAMESE_TEST_NAMES if is_test else ASSAMESE_TRAIN_NAMES
        e1, e2 = random.sample(pool, 2)
    else:
        pool = ASSAMESE_TEST_OBJECTS if is_test else ASSAMESE_TRAIN_OBJECTS
        e1_info, e2_info = random.sample(pool, 2)
        e1, e2 = e1_info[0], e2_info[0]

    if spec["type"] == "দাম":
        v1 = random.randint(10, 500) * 10
        v2 = random.randint(10, 500) * 10
        while v1 == v2:
            v2 = random.randint(10, 500) * 10
        context = f"তথ্য: {e1}ৰ দাম {v1} টকা আৰু {e2}ৰ দাম {v2} টকা।"
    elif spec["type"] == "উচ্চতা":
        v1 = random.randint(140, 195)
        v2 = random.randint(140, 195)
        while v1 == v2:
            v2 = random.randint(140, 195)
        context = f"তথ্য: {e1}ৰ উচ্চতা {v1} ছেন্টিমিটাৰ আৰু {e2}ৰ উচ্চতা {v2} ছেন্টিমিটাৰ।"
    elif spec["type"] == "বয়স":
        v1 = random.randint(12, 70)
        v2 = random.randint(12, 70)
        while v1 == v2:
            v2 = random.randint(12, 70)
        context = f"তথ্য: {e1}ৰ বয়স {v1} বছৰ আৰু {e2}ৰ বয়স {v2} বছৰ।"
    else:
        v1 = random.randint(5, 100)
        v2 = random.randint(5, 100)
        while v1 == v2:
            v2 = random.randint(5, 100)
        context = f"তথ্য: {e1}ৰ ওচৰত {v1} খন কিতাপ আছে আৰু {e2}ৰ ওচৰত {v2} খন কিতাপ আছে।"

    if random.random() < 0.5:
        question = f"প্ৰশ্ন: {spec['q_more']}"
        answer = e1 if v1 > v2 else e2
    else:
        question = f"প্ৰশ্ন: {spec['q_less']}"
        answer = e1 if v1 < v2 else e2

    full_prompt = f"{context} {question} উত্তৰ:"
    return {
        "category": "numeric_comparison",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


def generate_assamese_multihop_sample(is_test: bool = False) -> Dict[str, Any]:
    names_pool = ASSAMESE_TEST_NAMES if is_test else ASSAMESE_TRAIN_NAMES
    a, b, c = random.sample(names_pool, 3)

    p1 = f"{a} {b}তকৈ ডাঙৰ।"
    p2 = f"{b} {c}তকৈ ডাঙৰ।"
    premises = [p1, p2]
    if random.random() < 0.5:
        premises.reverse()
    context = f"তথ্য: {' '.join(premises)}"

    query_type = random.choice(["a_greater_c", "c_greater_a", "c_smaller_a"])
    if query_type == "a_greater_c":
        question = f"প্ৰশ্ন: {a} {c}তকৈ ডাঙৰ নেকি?"
        answer = "হয়"
    elif query_type == "c_greater_a":
        question = f"প্ৰশ্ন: {c} {a}তকৈ ডাঙৰ নেকি?"
        answer = "নহয়"
    else:
        question = f"প্ৰশ্ন: {c} {a}তকৈ সৰু নেকি?"
        answer = "হয়"

    full_prompt = f"{context} {question} উত্তৰ:"
    return {
        "category": "multihop_inequality",
        "context": context,
        "question": question,
        "full_prompt": full_prompt,
        "target": answer,
        "full_text": f"{full_prompt} {answer}",
    }


# ==============================================================================
# 4. DATASET CONSTRUCTION & SPLITTING
# ==============================================================================

def build_dataset(lang: str, n_train: int = 6000, n_val: int = 1000, n_test: int = 1000):
    print(f"\n--- Generating Synthetic Reasoning Corpus for {lang.upper()} ---")
    out_dir = PROJECT_ROOT / lang / "reasoning"
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_funcs = {
        "hindi": [
            generate_hindi_transitive_sample,
            generate_hindi_numeric_sample,
            generate_hindi_multihop_sample,
        ],
        "assamese": [
            generate_assamese_transitive_sample,
            generate_assamese_numeric_sample,
            generate_assamese_multihop_sample,
        ],
    }[lang]

    # Generate Train
    train_samples = []
    for i in range(n_train):
        fn = gen_funcs[i % 3]
        s = fn(is_test=False)
        s["id"] = f"{lang[:2]}_train_{i:05d}"
        train_samples.append(s)

    # Generate Val
    val_samples = []
    for i in range(n_val):
        fn = gen_funcs[i % 3]
        s = fn(is_test=False)
        s["id"] = f"{lang[:2]}_val_{i:05d}"
        val_samples.append(s)

    # Generate Test (Strictly held-out entities)
    test_samples = []
    for i in range(n_test):
        fn = gen_funcs[i % 3]
        s = fn(is_test=True)
        s["id"] = f"{lang[:2]}_test_{i:05d}"
        test_samples.append(s)

    # Save to JSONL and TXT
    for split_name, data in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        jsonl_path = out_dir / f"{split_name}.jsonl"
        txt_path = out_dir / f"{split_name}.txt"
        with open(jsonl_path, "w", encoding="utf-8") as fj, open(txt_path, "w", encoding="utf-8") as ft:
            for item in data:
                fj.write(json.dumps(item, ensure_ascii=False) + "\n")
                ft.write(item["full_text"] + "\n")
        print(f"  [✓] {split_name.capitalize():<5} split: {len(data):,} examples -> {jsonl_path.name}")

    # Summary manifest
    summary = {
        "language": lang,
        "splits": {
            "train": len(train_samples),
            "val": len(val_samples),
            "test": len(test_samples),
        },
        "categories": ["transitive_ordering", "numeric_comparison", "multihop_inequality"],
        "anti_leakage": {
            "held_out_test_entities": HINDI_TEST_NAMES if lang == "hindi" else ASSAMESE_TEST_NAMES,
            "train_entities": HINDI_TRAIN_NAMES if lang == "hindi" else ASSAMESE_TRAIN_NAMES,
        },
    }
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    build_dataset("hindi", n_train=6000, n_val=1000, n_test=1000)
    build_dataset("assamese", n_train=6000, n_val=1000, n_test=1000)
    print("\n[SUCCESS] Synthetic reasoning datasets successfully generated for both languages!")


if __name__ == "__main__":
    main()
