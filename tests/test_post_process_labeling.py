"""The mesh labels are the image labels, so the cell type mapping is a lookup:
imagestatistic.yml maps the original cell ids to the image labels, and those
survive the surface extraction and fTetWild unchanged (readme: 1 = ECS, 2..N).
"""

import yaml

from emimesh.clients.post_process_labeling import build_label_mapping, process_folder
from emimesh.extract_surfaces import ECS_LABEL

# as process_image writes it: {original cell id: image label}, cells from 2 up,
# 0 for what the processing dropped out of the domain
MAPPING = {
    864691135111111111: 2,  # neuron / 5P-ET
    864691135222222222: 3,  # neuron / 23P
    864691135333333333: 4,  # not in the cell type table
    864691135555555555: 5,  # astrocyte: the same value in both columns
    864691135444444444: 0,  # outside the domain
}
BASIC = {
    "864691135111111111": "neuron",
    "864691135222222222": "neuron",
    "864691135555555555": "astrocyte",
}
SPECIFIC = {
    "864691135111111111": "5P-ET",
    "864691135222222222": "23P",
    "864691135555555555": "astrocyte",
}


def write_stats(path, mapping=MAPPING):
    path.write_text(yaml.dump({"mapping": mapping}))
    return path


def test_labels_are_the_mesh_labels():
    """The keys are the image labels themselves, not a re-derived ordering."""
    assert build_label_mapping(MAPPING, BASIC) == {
        ECS_LABEL: "extracellular",
        2: "neuron",
        3: "neuron",
        4: "unknown",  # absent from the cell type table
        5: "astrocyte",
    }


def test_label_0_is_not_the_ecs():
    """0 is outside the domain; prepare_labels turns the background into ECS_LABEL."""
    mapping = build_label_mapping(MAPPING, BASIC)
    assert 0 not in mapping
    assert mapping[ECS_LABEL] == "extracellular"


def test_specific_types_keep_the_same_labels():
    """Both mappings share their keys, so the same {label: type} filtering works
    against either file."""
    basic = build_label_mapping(MAPPING, BASIC)
    specific = build_label_mapping(MAPPING, SPECIFIC)
    assert set(basic) == set(specific)
    assert specific[2] == "5P-ET" and basic[2] == "neuron"
    assert basic[5] == specific[5] == "astrocyte"  # non-neurons agree
    assert basic[ECS_LABEL] == specific[ECS_LABEL] == "extracellular"


def test_process_folder_writes_both(temp_dir):
    stats = write_stats(temp_dir / "imagestatistic.yml")
    out, neuron_out = temp_dir / "cell_type.yml", temp_dir / "neuron_type.yml"

    assert process_folder(
        stats, BASIC, output_path=out,
        neuron_type_lookup=SPECIFIC, neuron_type_output_path=neuron_out,
    )
    assert yaml.safe_load(out.read_text()) == build_label_mapping(MAPPING, BASIC)
    assert yaml.safe_load(neuron_out.read_text()) == build_label_mapping(MAPPING, SPECIFIC)


def test_second_mapping_is_optional(temp_dir):
    stats = write_stats(temp_dir / "imagestatistic.yml")
    out, neuron_out = temp_dir / "cell_type.yml", temp_dir / "neuron_type.yml"

    assert process_folder(stats, BASIC, output_path=out)
    assert out.exists()
    assert not neuron_out.exists()


def test_missing_mapping_key_is_reported(temp_dir, capsys):
    """imagestatistic.yml without 'mapping' is skipped, not crashed on."""
    stats = temp_dir / "imagestatistic.yml"
    stats.write_text(yaml.dump({"cell_labels": [2, 3]}))

    assert process_folder(stats, BASIC, output_path=temp_dir / "out.yml") is False
    assert "No 'mapping' found" in capsys.readouterr().out
