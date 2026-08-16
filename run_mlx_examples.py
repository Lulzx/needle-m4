#!/usr/bin/env python3
"""Run every `Try an example` case from cactuscompute.com/needle with MLX."""

import argparse
import json
import statistics
import sys

from needle.model.mlx import MLXNeedle, load_tokenizer


def tool(name, description, properties, required=()):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(required),
        },
    }


MOVE = tool(
    "move", "Drive the robot in a direction.",
    {
        "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
        "distance_m": {"type": "number", "description": "Distance in meters."},
    },
    ["direction", "distance_m"],
)
ROTATE = tool(
    "rotate", "Rotate the robot in place.",
    {
        "direction": {"type": "string", "enum": ["left", "right"]},
        "degrees": {"type": "number"},
    },
    ["direction", "degrees"],
)
GRIPPER = tool(
    "gripper", "Open or close the gripper.",
    {"action": {"type": "string", "enum": ["open", "close"]}},
    ["action"],
)


EXAMPLES = [
    {
        "key": "home", "label": "Smart home", "detail": "2 calls · parallel",
        "tools": [
            tool("set_lights", "Turn lights on or off or dim them.", {
                "room": {"type": "string", "description": "Which room."},
                "state": {"type": "string", "enum": ["on", "off"]},
                "brightness": {"type": "integer", "description": "Percent 1-100."},
            }, ["room", "state"]),
            tool("set_thermostat", "Set the target temperature.", {
                "room": {"type": "string"}, "temperature": {"type": "number"},
                "mode": {"type": "string", "enum": ["heat", "cool", "auto"]},
            }, ["room", "temperature"]),
            tool("lock_door", "Lock a door.", {
                "door": {"type": "string", "description": "Which door."},
            }, ["door"]),
        ],
        "query": "dim the bedroom lights to 20 percent and lock the front door",
        "expected": ["set_lights", "lock_door"],
    },
    {
        "key": "robot", "label": "Robot", "detail": "3-step sequence",
        "tools": [MOVE, ROTATE, GRIPPER],
        "query": "move forward 2 meters, turn left 90 degrees, then close the gripper",
        "expected": ["move", "rotate", "gripper"],
    },
    {
        "key": "gallery", "label": "Gallery", "detail": "2-step chain",
        "tools": [
            tool("create_album", "Create a new photo album.",
                 {"name": {"type": "string"}}, ["name"]),
            tool("move_photos", "Move photos into an album.", {
                "album": {"type": "string"},
                "filter": {"type": "string", "description": "Which photos, e.g. 'last weekend', 'screenshots'."},
            }, ["album", "filter"]),
            tool("delete_photos", "Delete photos.",
                 {"filter": {"type": "string"}}, ["filter"]),
        ],
        "query": "create an album called Summer 2026 and move the photos from last weekend into it",
        "expected": ["create_album", "move_photos"],
    },
    {
        "key": "device", "label": "Device control", "detail": "3 browser actions",
        "tools": [
            tool("open_website", "Open a website in a new tab.",
                 {"url": {"type": "string", "description": "The site to open."}}, ["url"]),
            tool("set_theme", "Change the page accent color.",
                 {"accent_color": {"type": "string", "description": "A color name or hex."}},
                 ["accent_color"]),
            tool("speak", "Say something out loud through the device speakers.",
                 {"text": {"type": "string"}}, ["text"]),
        ],
        "query": "make the accent green, open github.com, and say hello",
        "expected": ["set_theme", "open_website", "speak"],
    },
    {
        "key": "email", "label": "Extract → email", "detail": "structured call",
        "tools": [tool("send_email", "Send an email.", {
            "to": {"type": "string", "description": "Email address."},
            "subject": {"type": "string"}, "body": {"type": "string"},
        }, ["to", "subject", "body"])],
        "query": "send the receipt to finance@cactus.dev with subject expenses: Blue Bottle Coffee, $14.50, August 4th",
        "expected": ["send_email"],
    },
    {
        "key": "currency", "label": "Currency", "detail": "live API",
        "tools": [tool("convert_currency", "Convert an amount between currencies.", {
            "amount": {"type": "number"},
            "from_currency": {"type": "string", "description": "ISO code, e.g. USD."},
            "to_currency": {"type": "string", "description": "ISO code, e.g. EUR."},
        }, ["amount", "from_currency", "to_currency"])],
        "query": "how much is 250 dollars in euros",
        "expected": ["convert_currency"],
    },
    {
        "key": "document", "label": "Document", "detail": "field extraction",
        "tools": [tool("record_booking", "Record the details of a hotel booking.", {
            "hotel": {"type": "string"}, "confirmation_number": {"type": "string"},
            "guest_name": {"type": "string"}, "room_type": {"type": "string"},
            "check_in": {"type": "string"}, "check_out": {"type": "string"},
            "total": {"type": "number"}, "currency": {"type": "string"},
        }, ["confirmation_number", "check_in", "check_out", "total"])],
        "query": "extract the booking from this email: Dear Mr Okafor, thank you for choosing the Harbor Light Hotel. This email confirms reservation HL-88213 for a deluxe sea-view room, checking in on 14 September 2026 and checking out on 18 September 2026. The total for your stay is 642.50 euros, payable at checkout. Breakfast is included from 7am, and our shuttle meets the 9:40 ferry on request. We look forward to welcoming you. Warm regards, Reception.",
        "expected": ["record_booking"],
    },
    {
        "key": "sentiment", "label": "Sentiment", "detail": "classification",
        "tools": [tool("classify_sentiment", "Classify the sentiment of a message.", {
            "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral", "mixed"]},
        }, ["sentiment"])],
        "query": "classify the sentiment of this message: this is the worst purchase I have ever made, it broke in a day and support ignored me",
        "expected": ["classify_sentiment"],
    },
    {
        "key": "crowded", "label": "12 tools", "detail": "routing",
        "tools": [
            tool("set_lights", "Control lights.", {
                "room": {"type": "string"}, "state": {"type": "string", "enum": ["on", "off"]},
            }, ["room", "state"]),
            tool("set_thermostat", "Set temperature.",
                 {"temperature": {"type": "number"}}, ["temperature"]),
            tool("lock_door", "Lock a door.", {"door": {"type": "string"}}, ["door"]),
            tool("play_music", "Play music.", {"genre": {"type": "string"}}),
            tool("set_timer", "Set a timer.", {"time_human": {"type": "string"}}, ["time_human"]),
            tool("send_message", "Send a text.", {
                "recipient": {"type": "string"}, "message": {"type": "string"},
            }, ["recipient", "message"]),
            tool("create_note", "Create a note.", {"text": {"type": "string"}}, ["text"]),
            tool("start_vacuum", "Start the robot vacuum.", {"room": {"type": "string"}}),
            tool("water_plants", "Run the irrigation system.", {"zone": {"type": "string"}}),
            tool("open_blinds", "Open or close the blinds.", {
                "room": {"type": "string"},
                "position": {"type": "string", "enum": ["open", "closed", "half"]},
            }, ["room", "position"]),
            tool("preheat_oven", "Preheat the oven.",
                 {"temperature_c": {"type": "number"}}, ["temperature_c"]),
            tool("charge_car", "Start charging the car.",
                 {"limit_percent": {"type": "integer"}}),
        ],
        "query": "close the bedroom blinds halfway",
        "expected": ["open_blinds"],
    },
    {
        "key": "repeat", "label": "Repeated calls", "detail": "same tool · 2 calls",
        "tools": [tool("add_to_list", "Add one item to the shopping list.", {
            "item": {"type": "string"}, "quantity": {"type": "integer"},
        }, ["item"])],
        "query": "add 2 milk and 6 eggs to the shopping list",
        "expected": ["add_to_list", "add_to_list"],
    },
    {
        "key": "array", "label": "Array argument", "detail": "1 batched call",
        "tools": [tool("add_items", "Add items to the shopping list.", {
            "items": {"type": "array", "items": {"type": "string"}},
        }, ["items"])],
        "query": "add milk, eggs, and bread to the shopping list",
        "expected": ["add_items"],
    },
    {
        "key": "flight", "label": "Flight", "detail": "form filling",
        "tools": [tool("search_flights", "Search for flights.", {
            "from_city": {"type": "string"}, "to_city": {"type": "string"},
            "date": {"type": "string"},
            "direct_only": {"type": "boolean", "description": "Only non-stop flights."},
            "passengers": {"type": "integer"},
        }, ["from_city", "to_city"])],
        "query": "find non-stop flights from lagos to nairobi on december 3rd for two passengers",
        "expected": ["search_flights"],
    },
    {
        "key": "refuse", "label": "Off-topic", "detail": "empty call · refusal",
        "tools": [MOVE, ROTATE, GRIPPER],
        "query": "write me a short poem about the moon",
        "expected": [],
    },
]


def validate(example, calls, error=None):
    if error:
        return False, error
    names = [call.get("name") for call in calls]
    if names != example["expected"]:
        return False, f"expected calls {example['expected']}, got {names}"
    schemas = {schema["name"]: schema for schema in example["tools"]}
    for call in calls:
        schema = schemas.get(call.get("name"))
        if schema is None:
            return False, f"undeclared tool {call.get('name')!r}"
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            return False, f"{call['name']} arguments are not an object"
        parameters = schema["parameters"]
        properties = parameters.get("properties", {})
        unknown = set(arguments) - set(properties)
        if unknown:
            return False, f"{call['name']} has undeclared arguments {sorted(unknown)}"
        missing = set(parameters.get("required", ())) - set(arguments)
        if missing:
            return False, f"{call['name']} is missing required arguments {sorted(missing)}"
        for key, value in arguments.items():
            allowed = properties[key].get("enum")
            if allowed is not None and value not in allowed:
                return False, f"{call['name']}.{key}={value!r} is outside {allowed}"
    return True, None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/needle2.pkl")
    parser.add_argument("--example", action="append", choices=[e["key"] for e in EXAMPLES],
                        help="run only this example; repeat the option to select several")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--eager", action="store_true", help="disable MLX compilation")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit one machine-readable JSON object")
    parser.add_argument("--show-raw", action="store_true", help="print the model's marked-up text")
    parser.add_argument("--strict", action="store_true", help="exit non-zero if expected call names differ")
    return parser.parse_args()


def main():
    args = parse_args()
    selected = [e for e in EXAMPLES if not args.example or e["key"] in args.example]
    model = MLXNeedle.from_checkpoint(
        args.checkpoint, dtype=args.dtype, compile=not args.eager)
    tokenizer = load_tokenizer()

    if not args.no_warmup:
        first = selected[0]
        model.complete(first["tools"], first["query"], tokenizer, max_new_tokens=1)

    runs = []
    for example in selected:
        for repetition in range(args.repeat):
            result = model.complete(
                example["tools"], example["query"], tokenizer,
                max_new_tokens=args.max_new_tokens)
            names = [call.get("name") for call in result["function_calls"]]
            ok, validation_error = validate(
                example, result["function_calls"], result["error"])
            runs.append({
                "key": example["key"], "label": example["label"],
                "detail": example["detail"], "repetition": repetition + 1,
                "query": example["query"], "expected": example["expected"],
                "actual": names, "ok": ok, "validation_error": validation_error,
                **result,
            })

    summary = {
        "examples": len(selected), "runs": len(runs),
        "passed": sum(run["ok"] for run in runs),
        "median_prefill_tps": statistics.median(r["prefill_tps"] for r in runs),
        "median_decode_tps": statistics.median(r["decode_tps"] for r in runs),
        "max_peak_ram_mb": max(r["peak_ram_mb"] for r in runs),
        "device": "Apple GPU via MLX",
        "dtype": args.dtype,
        "compiled_decode": not args.eager,
    }

    if args.json:
        print(json.dumps({"summary": summary, "runs": runs}, indent=2))
    else:
        for run in runs:
            mark = "PASS" if run["ok"] else "FAIL"
            print(f"{mark:4}  {run['label']:<18} {run['prefill_tps']:7.0f} prefill tok/s  "
                  f"{run['decode_tps']:6.1f} decode tok/s  {run['peak_ram_mb']:6.1f} MB")
            print(f"      expected {run['expected']}  actual {run['actual']}")
            if run["error"]:
                print(f"      error: {run['error']}")
            elif run["validation_error"]:
                print(f"      error: {run['validation_error']}")
            if args.show_raw:
                print(f"      raw: {run['text']}")
        print(f"\n{summary['passed']}/{summary['runs']} passed · median "
              f"{summary['median_prefill_tps']:.0f} prefill tok/s · "
              f"{summary['median_decode_tps']:.1f} decode tok/s · "
              f"{summary['max_peak_ram_mb']:.1f} MB peak MLX memory")

    if args.strict and summary["passed"] != summary["runs"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
