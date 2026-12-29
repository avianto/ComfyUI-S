#!/usr/bin/env python3
"""Build General Edit and two-image Identity Edit from the V2 portrait template."""
import copy, json, os

own = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sdmlx-templates", "own", "krea2")
base = json.load(open(os.path.join(own, "sdmlx_krea2_identity_edit.json")))
CKPT = "diffusion_models/Krea 2/krea2_turbo_1.0.safetensors"
ALIGNED, BESIDE = "aligned (trained)", "beside (right of target)"


def make(name, wid, lora, boosts, positions, prompt, size, images, prefix, note):
    d = copy.deepcopy(base)
    d["id"] = wid
    n = {x["id"]: x for x in d["nodes"]}
    n[1]["widgets_values"] = [CKPT, "auto", "auto"]
    n[4]["widgets_values"][0] = prompt
    n[6]["widgets_values"] = [*size, 1]
    n[6]["title"] = "Bildgröße des Ergebnisses"
    n[7]["widgets_values"][2] = 8
    n[8]["widgets_values"] = [prefix]
    patch = n[13]
    # ref_boost_a, ref_boost, fit_mode, lora_name, boost_by_image, lora_strength, ref_position_a, ref_position
    patch["widgets_values"] = [boosts[0], boosts[1], "fit", "Krea2/" + lora, True, 1.0, *positions]
    assert [i["name"] for i in patch["inputs"][-2:]] == ["ref_position_a", "ref_position"]
    patch["size"] = [440, 460]
    n[10]["widgets_values"] = [images[0], "image"]
    n[10]["title"] = "Bild 1"
    n[20]["title"] = "Anleitung"
    n[20]["widgets_values"] = [note]
    if len(images) == 2:
        n[10]["title"] = "Bild 1: die Szene"
        b = copy.deepcopy(n[10])
        b.update(id=11, title="Bild 2: die Person", pos=[30, 1080], widgets_values=[images[1], "image"])
        b["outputs"][0]["links"] = []
        d["nodes"].append(b)
        for target in (4, 5, 13):
            slot, inp = next((i, x) for i, x in enumerate(n[target]["inputs"]) if x["name"] in ("image_b", "source_image_b"))
            d["last_link_id"] += 1
            inp["link"] = d["last_link_id"]
            b["outputs"][0]["links"].append(d["last_link_id"])
            d["links"].append([d["last_link_id"], 11, 0, target, slot, "IMAGE"])
    json.dump(d, open(os.path.join(own, name), "w"), ensure_ascii=False, indent=1)


make("sdmlx_krea2_general_edit_v2.json", "6b1f0c52-5d0a-4c1e-9a55-2f8f6d3f4a01", "krea2_general_edit_v2.safetensors",
     (4, 1), (ALIGNED, ALIGNED), "Recolor the cup to glossy cobalt blue and place a lemon next to it.", (1024, 1024), ["cup.png"],
     "Krea2/general_edit_v2",
     "Krea 2 General Edit V2: Bild per Anweisung ändern\n\n"
     "Braucht krea2_general_edit_v2.safetensors im LoRA-Ordner Krea2 (https://huggingface.co/conradlocke/krea2-identity-edit).\n"
     "Für: entfernen, umfärben, Licht, Jahreszeit, Hintergrund, Objekte hinzufügen, Schrift, Kleidung, Stil.\n\n"
     "1. Bild 1 wählen.  2. Auf Englisch schreiben, was sich ändern soll.  3. Bildgröße möglichst im Seitenverhältnis des Originals.\n\n"
     "img_1_boost 4 ist die Empfehlung des Autors: höher = näher am Original, niedriger = mehr Änderung.\n"
     "Große Dinge entfernen klappt mit Turbo oft nicht: dafür Krea 2 Raw mit 20 Schritten und CFG 3.\n"
     "Nur eines der beiden V2-LoRAs laden: beide zusammen mit Stärke 1 ergeben Rauschen.\n"
     "Lizenz der V2-LoRAs: privat frei, kommerziell nur mit Erlaubnis des Autors.")
make("sdmlx_krea2_identity_edit_v2.json", "6b1f0c52-5d0a-4c1e-9a55-2f8f6d3f4a02", "krea2_identity_edit_v2.safetensors",
     (1, 2.5), (ALIGNED, BESIDE), "Place this woman on the green sofa, sitting relaxed with a cup of tea, full body visible.", (1152, 896),
     ["krea2_livingroom.png", "woman.png"], "Krea2/identity_edit_v2",
     "Krea 2 Identity Edit V2: Person in eine Szene setzen\n\n"
     "Braucht krea2_identity_edit_v2.safetensors im LoRA-Ordner Krea2 (https://huggingface.co/conradlocke/krea2-identity-edit).\n\n"
     "Bild 1 ist immer die Szene, Bild 2 die Person. Auf Englisch schreiben, was die Person tut, was sie trägt und wie viel von ihr zu sehen ist.\n\n"
     "Neu in V2: img_1_position / img_2_position\n"
     "- aligned: Bild liegt genau auf dem Ergebnis, der Aufbau bleibt (gut für die Szene)\n"
     "- beside: Bild liegt daneben, die Person bleibt erkennbar, darf aber Haltung und Größe frei ändern (gut für die Person)\n"
     "- bag of features: experimentell\n\n"
     "Nur eine Person ohne Szene: Bild 2 löschen und die Person als Bild 1 laden, img_1_boost 2, img_1_position beside oder aligned.\n"
     "img_2_boost 2 bis 3: höher = ähnlicher.\n"
     "Nur eines der beiden V2-LoRAs laden. Lizenz: privat frei, kommerziell nur mit Erlaubnis des Autors.")
