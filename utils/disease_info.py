import json

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

KNOWLEDGE_PATH = ROOT_DIR / "knowledge" / "diseases.json"


def load_disease_information():

    with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as file:

        return json.load(file)


def get_disease_info(class_name):

    disease_data = load_disease_information()

    return disease_data.get(class_name)