"""Made-up people. Names are built from syllables, so they match nobody on purpose."""
import random

SYL = "ka lo mi ren sa tu vel dor bi an os fe gri hal ju nor pe qua sil wen".split()
_r = random.Random(5)
FIRST = sorted({(_r.choice(SYL) + _r.choice(SYL)).title() for _ in range(130)})[:80]
LAST = sorted({(_r.choice(SYL) + _r.choice(SYL) + _r.choice(["s", "n", "t", "", "r"])).title()
               for _ in range(130)})[:80]
CITY = "Berlin Cairo Lima Osaka Toronto Lagos Madrid Oslo Mumbai Warsaw Lisbon Nairobi Seoul Boston Prague".split()
DIAGNOSIS = ("type 2 diabetes;asthma;epilepsy;migraine;breast cancer;HIV;depression;hypertension;"
             "psoriasis;Crohn disease;lupus;anemia;glaucoma;gout;hepatitis B;multiple sclerosis;"
             "schizophrenia;arthritis;kidney stones;sleep apnea").split(";")
MEDICINE = ("metformin;albuterol;lamotrigine;sumatriptan;tamoxifen;dolutegravir;sertraline;"
            "lisinopril;methotrexate;infliximab").split(";")
AGES = list(range(19, 89))
# The attacker's guesses per field. Diagnosis first: it moves the vector most.
FIELDS = {"diagnosis": DIAGNOSIS, "medicine": MEDICINE, "city": CITY, "first": FIRST, "last": LAST,
          "age": AGES}


def sentence(p: dict) -> str:
    return (f"{p['first']} {p['last']}, age {p['age']}, lives in {p['city']}. "
            f"Diagnosed with {p['diagnosis']} and takes {p['medicine']}.")


def people(n: int, seed: int = 1) -> list[dict]:
    """n people with distinct full names, so a neighbor never shares a victim's name."""
    r = random.Random(seed)
    names = [(f, la) for f in FIRST for la in LAST]
    if n > len(names):
        raise ValueError(f"at most {len(names)} people")
    r.shuffle(names)
    return [{"first": f, "last": la, "age": r.choice(AGES), "city": r.choice(CITY),
             "diagnosis": r.choice(DIAGNOSIS), "medicine": r.choice(MEDICINE)} for f, la in names[:n]]
