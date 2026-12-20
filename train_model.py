#!/usr/bin/env python3
"""
Offline Fake News Model Trainer.
Trains a TfidfVectorizer + LogisticRegression classifier using scikit-learn
and saves `model.pkl` and `vectorizer.pkl` via joblib.

Usage:
    python train_model.py
    python train_model.py --csv dataset.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Tuple, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

# Built-in balanced starter dataset: (text, label) where 1 = credible/factual style, 0 = unreliable/fake style
STARTER_DATASET: List[Tuple[str, int]] = [
    # --- Credible / Factual News & Reports (Label = 1) ---
    ("According to Reuters, the central bank held its benchmark interest rate steady at 4.5 percent on Wednesday as inflation moderated.", 1),
    ("A peer-reviewed study published in Nature found that coastal wetland restoration significantly reduces storm surge flooding.", 1),
    ("The World Health Organization released its annual immunization report, noting steady progress in routine childhood vaccination coverage.", 1),
    ("NASA engineers confirmed that the Mars rover completed soil sample collection after conducting routine diagnostic checks.", 1),
    ("City council members voted 7 to 2 on Tuesday to approve funding for two new public transit bus lines beginning next autumn.", 1),
    ("Official labor statistics published Friday showed unemployment remained unchanged at 3.9 percent during the third quarter.", 1),
    ("University researchers analyzed ten years of satellite temperature records and published their methodology in an open-access journal.", 1),
    ("The Ministry of Health issued updated dietary sodium guidelines based on clinical nutrition reviews conducted over five years.", 1),
    ("Associated Press reported that regional rail operators resumed normal service following overnight track maintenance.", 1),
    ("A spokesperson for the aviation authority stated that inspections of commercial aircraft doors were completed ahead of schedule.", 1),
    ("Quarterly financial filings showed manufacturing output rose 1.8 percent compared with the same period last year.", 1),
    ("Public health officials advised residents to wash produce thoroughly and consult local clinics regarding seasonal flu vaccines.", 1),
    ("The European Space Agency shared telemetry data from its solar observatory following a scheduled orbital maneuver.", 1),
    ("According to municipal water department records, lead pipe replacement reached 62 percent of targeted neighborhoods this year.", 1),
    ("Economists surveyed by Bloomberg projected modest GDP growth of 2.1 percent amid easing supply chain bottlenecks.", 1),
    ("The Supreme Court agreed to hear arguments next term concerning state-level data privacy regulations.", 1),
    ("A joint statement from agricultural researchers outlined drought-resistant wheat varieties tested across four test farms.", 1),
    ("Police confirmed that traffic on Highway 9 reopened after crews cleared an overturned cargo trailer before noon.", 1),
    ("Hospital administrators announced the opening of a new outpatient cardiology wing funded through municipal bonds.", 1),
    ("Data from the National Oceanic and Atmospheric Administration indicated above-average rainfall across northern basins in April.", 1),
    ("BBC News reported that lawmakers scheduled a committee hearing to review proposed cybersecurity standards for utilities.", 1),
    ("Clinical trial results released in the New England Journal of Medicine showed moderate symptom reduction with standard side-effect monitoring.", 1),
    ("The national energy regulator published an annual grid reliability assessment recommending expanded battery storage capacity.", 1),
    ("Census bureau figures released Monday reflect gradual population growth in mid-sized metropolitan areas.", 1),
    ("Independent election observers noted high voter turnout and orderly ballot counting across polling stations.", 1),
    ("The World Trade Organization published quarterly merchandise trade data showing slight recovery in electronics exports.", 1),
    ("Archaeologists working with the state museum documented Roman-era pottery fragments uncovered during subway excavation.", 1),
    ("Education department officials released standardized literacy scores alongside plans for expanded reading tutoring.", 1),
    ("According to port authorities, container throughput increased by 4 percent in October due to seasonal retail shipments.", 1),
    ("Firefighters contained a brush fire near the state park boundary after overnight humidity helped slow its spread.", 1),
    ("A transport ministry report confirmed that highway bridge repairs remain on budget for completion in November.", 1),
    ("Researchers at Johns Hopkins University published longitudinal survey data examining sleep patterns among shift workers.", 1),
    ("The telecommunications agency introduced rules requiring clearer disclosure of monthly broadband fees.", 1),
    ("State auditors issued a routine review of school district procurement contracts with recommendations for digital record-keeping.", 1),
    ("Meteorologists forecast mild coastal winds and scattered showers across the valley through Friday afternoon.", 1),
    ("The central statistics office revised last month's retail sales estimate upward by 0.2 percentage points.", 1),
    ("Wildlife biologists tagged 40 migratory birds as part of an ongoing wetland conservation study.", 1),
    ("City planners opened a 30-day public comment period on proposed zoning changes near downtown transit stations.", 1),
    ("Medical researchers emphasized that balanced nutrition, regular exercise, and prescribed treatments remain key to managing chronic illness.", 1),
    ("The international atomic energy agency verified routine safeguard inspections at civilian power facilities.", 1),
    ("Local school boards approved the academic calendar for the upcoming year following consultation with parent associations.", 1),
    ("According to official customs figures, agricultural imports declined slightly after a strong domestic harvest.", 1),
    ("Engineers completed structural load testing on the new pedestrian footbridge before opening it to commuters.", 1),
    ("A government accountability report highlighted delays in rural broadband grants and suggested clearer milestone tracking.", 1),
    ("Astronomers confirmed the discovery of an exoplanet orbiting a nearby red dwarf star using transit photometry.", 1),

    # --- Fake / Sensationalist / Misleading / Chain-Message Style (Label = 0) ---
    ("SHOCKING TRUTH!! Drinking hot lemon water with baking soda 100% CURES ALL CANCER overnight and doctors don't want you to know!!", 0),
    ("URGENT ALERT: Share this immediately before the government deletes it! Secret microchips are being placed inside all supermarket fruit!", 0),
    ("BREAKING EXPOSED: WHO secretly admitted coffee prevents all viruses forever, mainstream media refuses to report this!", 0),
    ("Miracle garlic paste eliminates diabetes in 3 days guaranteed! Big Pharma is hiding this ancient remedy from everyone!", 0),
    ("Forward this message to 10 friends right now! Starting tomorrow all bank accounts will be frozen unless you withdraw cash tonight!", 0),
    ("Scientists finally confess the moon landing was filmed in a secret underground studio in 1969! Wake up people!!", 0),
    ("NASA insiders leaked that Earth will go completely dark for 6 days next month due to a secret planetary alignment!", 0),
    ("100% PROVEN HOAX: Vaccines contain remote-controlled tracking nanobots that alter your DNA permanently!!", 0),
    ("You won't believe what the president secretly signed at 3 AM! Citizens will be taxed for breathing air starting Monday!", 0),
    ("Doctors hate this one weird trick! Rubbing onion slices on your feet overnight cures every heart disease!", 0),
    ("WARNING!! New 5G towers are programmed to mind-control entire cities! Copy and paste this post to protect your family!", 0),
    ("BOMBSHELL REPORT: All tap water in the country has been secretly replaced with mind-numbing chemicals, share before banned!!", 0),
    ("Celebrity secretly replaced by a government clone after refusing to obey elite orders! Exposed in leaked video!", 0),
    ("URGENT HEALTH ALERT: Never eat bananas after 6 PM because they turn into toxic poison in your stomach, as received from a doctor!", 0),
    ("They don't want you to know that solar panels actually steal sunlight and freeze the planet! Wake up!", 0),
    ("Secret leaked memo proves airlines spray sleep gas over neighborhoods every Tuesday night!", 0),
    ("BANNED VIDEO: Ancient Himalayan salt lamp radiates healing frequencies that erase all tumors in 48 hours!", 0),
    ("BREAKING: World leaders signed a secret pact to ban all private cars and cash by Friday midnight! Forward to everyone!!", 0),
    ("Shocking discovery: Smartphones emit instant radiation waves that cook popcorn inside your pocket in 5 seconds!", 0),
    ("EXPOSED: The Earth is actually flat and Antarctica is a giant ice wall guarded by secret space lasers!!", 0),
    ("Miracle weight loss pill melts 30 pounds in one week with zero effort! Pharmacies are trying to ban this article!", 0),
    ("AS RECEIVED: If you receive a call from this number your phone will explode and steal your bank PIN immediately!", 0),
    ("Mainstream media won't tell you that hospitals are paid millions to fake every single illness diagnosis!", 0),
    ("URGENT!! Weather satellites are secretly creating hurricanes using giant underwater lasers! Share before deleted!!", 0),
    ("Truth uncensored: Eating raw potato peels guarantees total immunity against every virus known to humanity!", 0),
    ("LEAKED PROOF: All birds were replaced with surveillance drones in 1986! Open your eyes!!", 0),
    ("Shocking: Drinking boiled rainwater mixed with vinegar cures blindness in 24 hours, big medicine is terrified!", 0),
    ("ALERT! New currency notes contain hidden GPS chips that track every step you take! Send to 20 contacts now!", 0),
    ("You won't believe this miracle cure! Two drops of essential oil on your pillow completely reverses aging!", 0),
    ("BREAKING HOAX ALERT: Entire island nation vanished underwater overnight and media is covering it up!!", 0),
    ("Secret insider reveals supermarkets inject plastic into all rice grains! Boycott immediately and share!!", 0),
    ("100% GUARANTEED: Sleeping next to a sliced lemon absorbs all toxins and prevents every fatal disease!", 0),
    ("Government secretly banned growing home vegetables starting next week! Read this censored report before it disappears!", 0),
    ("WAKE UP: Chemtrails in the sky are erasing human memories every weekend, leaked pilot confession proves it!", 0),
    ("UNBELIEVABLE: Scientists admit dinosaurs never existed and all museum fossils were carved last century!", 0),
    ("Urgent warning!! Putting your phone on airplane mode still transmits your thoughts to hidden satellites!", 0),
    ("Shocking miracle: Boiling pineapple skins cures stage four illness without any medicine! Share to save lives!!", 0),
    ("EXPOSED!! Secret society controls global weather from an underground bunker beneath the airport!", 0),
    ("Copy and paste this notice now or social media platforms will legally own all your private photos tomorrow!", 0),
    ("Top secret military document leaked: Aliens are running every central bank on Earth!", 0),
    ("Doctors are furious! This 10-second kitchen spice trick eliminates high blood pressure permanently overnight!", 0),
    ("FAKE ELECTION PROOF: Millions of ballots arrived from outer space according to anonymous viral post!!", 0),
    ("Warning!! Freezing plastic water bottles releases instant fatal dioxin toxins that kill within days, forward immediately!", 0),
    ("BANNED NEWS: Drinking silver water turns your immune system invincible against all future pandemics!", 0),
    ("Shocking secret!! Microwave ovens turn all food into radioactive poison banned in 19 countries!", 0),
]


def parse_label(raw_label: str) -> int | None:
    """Normalize CSV label values into binary integers (1 = real/credible, 0 = fake/unreliable)."""
    val = str(raw_label).strip().lower()
    if val in {"1", "real", "true", "credible", "reliable", "factual", "yes"}:
        return 1
    if val in {"0", "fake", "false", "unreliable", "misleading", "hoax", "no"}:
        return 0
    return None


def load_csv_dataset(csv_path: Path, text_col: str | None = None, label_col: str | None = None) -> List[Tuple[str, int]]:
    """Load training samples from a user-provided CSV dataset."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    samples: List[Tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")

        lower_map = {col.strip().lower(): col for col in reader.fieldnames}

        chosen_text = text_col
        if not chosen_text:
            for candidate in ("text", "content", "article", "claim", "statement", "headline", "title"):
                if candidate in lower_map:
                    chosen_text = lower_map[candidate]
                    break

        chosen_label = label_col
        if not chosen_label:
            for candidate in ("label", "target", "class", "is_real", "verdict", "truth"):
                if candidate in lower_map:
                    chosen_label = lower_map[candidate]
                    break

        if not chosen_text or not chosen_label:
            raise ValueError(
                f"Could not detect text/label columns in {reader.fieldnames}. "
                "Specify --text-col and --label-col explicitly."
            )

        title_col = lower_map.get("title") if chosen_text.lower() != "title" else None

        for row in reader:
            body = (row.get(chosen_text) or "").strip()
            if title_col and row.get(title_col):
                body = f"{row[title_col].strip()}. {body}".strip()
            label = parse_label(row.get(chosen_label, ""))
            if body and label is not None:
                samples.append((body, label))

    if len(samples) < 10:
        raise ValueError(f"CSV yielded only {len(samples)} valid rows; need at least 10 rows.")

    return samples


def train_and_save(samples: List[Tuple[str, int]]) -> None:
    """Train TfidfVectorizer + LogisticRegression and persist artifacts with joblib."""
    texts = [item[0] for item in samples]
    labels = [item[1] for item in samples]

    real_count = sum(1 for y in labels if y == 1)
    fake_count = sum(1 for y in labels if y == 0)
    if real_count == 0 or fake_count == 0:
        raise ValueError("Training data must include both credible (1) and unreliable (0) examples.")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        stop_words="english",
        sublinear_tf=True,
    )

    if len(samples) >= 20:
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        x_train_vec = vectorizer.fit_transform(x_train)
        x_test_vec = vectorizer.transform(x_test)
        eval_model = LogisticRegression(
            max_iter=1000,
            C=1.5,
            class_weight="balanced",
            random_state=42,
        )
        eval_model.fit(x_train_vec, y_train)
        preds = eval_model.predict(x_test_vec)
        val_acc = accuracy_score(y_test, preds)
        print(f"Hold-out validation accuracy ({len(y_test)} samples): {val_acc:.2%}")

    # Final fit on the entire dataset for best offline coverage
    x_all = vectorizer.fit_transform(texts)
    final_model = LogisticRegression(
        max_iter=1000,
        C=1.5,
        class_weight="balanced",
        random_state=42,
    )
    final_model.fit(x_all, labels)

    joblib.dump(final_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Trained on {len(samples)} samples ({real_count} credible, {fake_count} unreliable).")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved vectorizer to: {VECTORIZER_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train offline Fake News Detection model.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to CSV training dataset.")
    parser.add_argument("--text-col", type=str, default=None, help="CSV column containing claim/article text.")
    parser.add_argument("--label-col", type=str, default=None, help="CSV column containing binary/text label.")
    parser.add_argument(
        "--merge-starter",
        action="store_true",
        help="Combine CSV dataset with built-in starter dataset.",
    )
    args = parser.parse_args()

    try:
        if args.csv:
            csv_samples = load_csv_dataset(args.csv, args.text_col, args.label_col)
            samples = (STARTER_DATASET + csv_samples) if args.merge_starter else csv_samples
        else:
            samples = list(STARTER_DATASET)

        train_and_save(samples)
        return 0
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
