# SPDX-License-Identifier: Apache-2.0
"""Make 125 original general-capability conversations under Apache-2.0."""

import argparse
import random
from fractions import Fraction

from assemble_pilot import DEFAULT_SEED
from pilot_io import fingerprint, json_text, write_jsonl

FACTS = (
    ("What gas makes up most of Earth's dry atmosphere?", "Nitrogen."),
    ("Which organelle is the main site of ATP production in a typical animal cell?", "The mitochondrion."),
    (
        "In which direction does conventional current flow through a resistor?",
        "From higher electric potential to lower electric potential.",
    ),
    ("Which planet in the Solar System has the shortest orbital period?", "Mercury."),
    ("What process transfers heat through bulk movement of a fluid?", "Convection."),
    ("What does an ocean tide gauge measure?", "Water surface height relative to a local reference."),
    ("What is the name for the quantity of matter per unit volume?", "Density."),
    ("Which ion is represented by the symbol Na⁺?", "A sodium ion."),
    ("What does the prefix micro mean in SI units?", "One millionth."),
    ("Which two simple sugars make up sucrose?", "Glucose and fructose."),
    (
        "Why can sound not propagate through a vacuum?",
        "Sound is a mechanical wave and needs matter to transmit pressure changes.",
    ),
    ("What is the principal ingredient in traditional porcelain clay?", "Kaolin."),
    ("What attaches a skeletal muscle to a bone?", "A tendon."),
    ("What layer of the atmosphere contains most weather?", "The troposphere."),
    ("What are the two elements in pure silicon dioxide?", "Silicon and oxygen."),
    ("What shape do lines of equal pressure take on a weather chart?", "They are contour lines called isobars."),
    ("What mathematical operation reverses differentiation up to an additive constant?", "Indefinite integration."),
    ("What compound gives vinegar its characteristic acidity?", "Acetic acid."),
    ("Which instrument measures atmospheric pressure?", "A barometer."),
    (
        "What is the primary purpose of a fuse in an electrical circuit?",
        "It opens the circuit when excessive current heats and melts its element.",
    ),
    (
        "What is the usual boiling point of pure water at one standard atmosphere?",
        "Approximately 100 degrees Celsius.",
    ),
    ("Which property of a sound wave determines its perceived pitch most directly?", "Frequency."),
    (
        "What is the common name for the boundary between two tectonic plates moving away from one another?",
        "A divergent plate boundary.",
    ),
    ("What is the term for an animal that maintains a stable internal body temperature?", "A homeotherm."),
    (
        "Why does a metal spoon feel colder than a wooden spoon at the same room temperature?",
        "Metal conducts heat away from your hand faster.",
    ),
    (
        "What is the effect of a catalyst on activation energy?",
        "It provides a reaction pathway with lower activation energy.",
    ),
    ("What is the place where a river enters the ocean called?", "Its mouth."),
    ("In music, how many semitones are in a perfect fourth?", "Five semitones."),
    ("What causes the seasons on Earth?", "Earth's axial tilt changes solar angle and day length during its orbit."),
    ("What is the word for the smallest meaningful unit in a language?", "Morpheme."),
    ("What is the inverse operation of exponentiation when solving for an exponent?", "Taking a logarithm."),
    (
        "If a material is ductile, how can it deform before it breaks?",
        "It can stretch or otherwise deform plastically, such as when drawn into a wire.",
    ),
)
NAMES = ("cedar", "spruce", "willow", "maple", "juniper", "alder", "aspen", "larch", "elm", "beech")
TOOL = {
    "type": "function",
    "function": {
        "name": "read_stock",
        "description": "Return the current stock count and unit for an item at a named location.",
        "parameters": {
            "type": "object",
            "properties": {"item": {"type": "string"}, "location": {"type": "string"}},
            "required": ["item", "location"],
        },
    },
}


def row(kind, index, messages, tools=None):
    return {
        "id": f"replay-{kind}-{index:03}",
        "source": "original_replay",
        "license": "Apache-2.0",
        "replay_type": kind,
        "messages": messages,
        "tools": tools or [],
    }


def plain(kind, index, question, answer, reasoning):
    return row(
        kind,
        index,
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer, "reasoning_content": reasoning},
        ],
    )


def make_replay(seed):
    rng = random.Random(fingerprint([seed, "general-replay"]))
    rows = [
        plain("knowledge", index, question, answer, f"Recall the standard scientific answer to: {question}")
        for index, (question, answer) in enumerate(FACTS)
    ]
    for index in range(31):
        a, b, c = rng.sample(range(6, 88), 3)
        if index % 4 == 0:
            question = f"A shop received {a} boxes of {b} clips. It sold {c} clips. How many clips remain?"
            answer = f"{a} × {b} = {a * b} clips arrived. {a * b} − {c} = {a * b - c} clips remain."
            reasoning = f"Multiply {a} by {b} to get {a * b} clips, then subtract {c} sold clips for {a * b - c}."
        elif index % 4 == 1:
            question = f"Reduce {a * c}/{b * c} to lowest terms. Return the fraction only."
            fraction = Fraction(a, b)
            answer = f"{fraction.numerator}/{fraction.denominator}"
            reasoning = f"Cancel the common factor {c} from {a * c}/{b * c} and simplify {a}/{b} to {answer}."
        elif index % 4 == 2:
            question = f"Find the mean of {a}, {b}, and {c}. Give the exact value as a number or simplified fraction."
            answer = str(Fraction(a + b + c, 3))
            reasoning = f"Sum {a} + {b} + {c} = {a + b + c} and divide by 3 to get the exact mean {answer}."
        else:
            question = f"A rectangular floor is {a} cm wide and {b} cm long. What is its perimeter in centimetres?"
            answer = f"2 × ({a} + {b}) = {2 * (a + b)} cm."
            reasoning = f"Add width {a} cm and length {b} cm to get {a + b} cm, then double to {2 * (a + b)} cm."
        rows.append(plain("math", index, question, answer, reasoning))

        name_list = rng.sample(NAMES, 5)
        if index % 3 == 0:
            question = (
                f"Sort these identifiers in reverse alphabetical order: {', '.join(name_list)}. "
                "Return a single comma-separated line with no extra text."
            )
            answer = ", ".join(sorted(name_list, reverse=True))
            reasoning = (
                "Sort the five identifiers in descending alphabetical order and return only the comma-separated line."
            )
        elif index % 3 == 1:
            question = (
                f"Choose the second and fifth identifiers from this list: {', '.join(name_list)}. "
                'Return a JSON object whose only keys are "second" and "fifth".'
            )
            answer = json_text({"second": name_list[1], "fifth": name_list[4]})
            reasoning = f"Pick the second item ({name_list[1]}) and fifth item ({name_list[4]}) and return the requested JSON object."
        else:
            question = (
                f"Convert these identifiers to uppercase: {', '.join(name_list)}. "
                "Keep their order. Separate them using one slash with no spaces."
            )
            answer = "/".join(name.upper() for name in name_list)
            reasoning = "Convert each identifier to uppercase in its given order and join with single slashes."
        rows.append(plain("instruction", index, question, answer, reasoning))

        item = f"{rng.choice(NAMES)} wood screws"
        location = f"workshop bay {index + 1}"
        count = rng.randint(2, 260)
        call_id = f"replay-stock-{index}"
        rows.append(
            row(
                "tool",
                index,
                [
                    {
                        "role": "user",
                        "content": f"How many boxes of {item} are in {location}? Check the live stock record.",
                    },
                    {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": f"Look up the live stock record for {item} at {location} using read_stock.",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "read_stock",
                                    "arguments": json_text({"item": item, "location": location}),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": "read_stock",
                        "content": json_text({"count": count, "unit": "boxes"}),
                    },
                    {
                        "role": "assistant",
                        "content": f"There are {count} boxes of {item} in {location}.",
                        "reasoning_content": f"The live stock record reports {count} boxes of {item} in {location}.",
                    },
                ],
                [TOOL],
            )
        )
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_jsonl(args.output, make_replay(args.seed))


if __name__ == "__main__":
    main()
