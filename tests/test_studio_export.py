"""
Tests for the DataPilot Studio code export.

The export makes one promise to the reader: the script it hands over reproduces
the pass the studio measured. That promise is the reason the feature is worth
having, so it is checked here by executing the generated code and comparing its
accounting with the studio's own numbers.
"""

import json

import pytest

from studio.analysis import demo_data, prepare_data
from studio.export_code import export

OPTIONS = {"duplicates": True, "missing": "fill-median", "outliers": "clip", "scale": False}


class TestStudioExport:
    """Test cases for the exported cleaning pass and pipeline."""

    @pytest.fixture
    def frame(self):
        """The deterministic synthetic retail sample the studio ships."""
        return demo_data()

    def run_exported(self, content, frame):
        """Execute a generated script in-process and hand back its namespace.

        The `__name__` guard is honoured, so the CLI entry point stays dormant
        and the individual steps can be driven directly.
        """
        namespace = {"__name__": "exported_pipeline"}
        exec(compile(content, "<exported>", "exec"), namespace)
        return namespace

    def cleaned_by_export(self, namespace, frame):
        """Run the exported steps in order, exactly as its own main() would."""
        working = frame
        for step in ("drop_duplicate_rows", "resolve_missing", "resolve_outliers", "standardize"):
            working = namespace[step](working)
        return namespace["account"](working)

    def test_exported_script_reproduces_the_studio_accounting(self, frame):
        """The generated code must land on the same before/after counts."""
        result = export({"scope": "clean", "format": "py", **OPTIONS}, frame)
        exported = self.run_exported(result["content"], frame)
        after = self.cleaned_by_export(exported, frame)
        studio = prepare_data(frame, OPTIONS)

        for key in ("rows", "cells", "missing", "duplicates", "outlierRows"):
            assert after[key] == studio["after"][key], key
        assert result["after"] == studio["after"]

    def test_header_documents_the_measured_numbers(self, frame):
        """The claim in the header is the same measurement, written down."""
        result = export({"scope": "clean", "format": "py", **OPTIONS}, frame)
        header = result["content"].split('"""')[1]

        assert "Studio measured this pass on exactly these options" in header
        assert "2,400" in header
        for label in ("rows", "cells", "missing", "duplicates", "outlierRows"):
            assert label in header
        # The 36 injected missing values were filled, so the header must show it.
        assert "missing                  36        0" in header

    def test_exported_script_is_valid_python_and_self_contained(self, frame):
        """It must compile, and carry no dependency on DataPilot."""
        result = export({"scope": "clean", "format": "py", **OPTIONS}, frame)
        compile(result["content"], result["filename"], "exec")
        assert "import studio" not in result["content"]
        assert "from studio" not in result["content"]

    def test_pipeline_export_includes_the_model_stage(self, frame):
        """The full pipeline compiles and names the target it will predict."""
        result = export({"scope": "pipeline", "format": "py", "target": "category",
                         "task": "classification", **OPTIONS}, frame)
        compile(result["content"], result["filename"], "exec")
        assert 'TARGET = "category"' in result["content"]
        assert "def compare_models(" in result["content"]
        assert result["filename"].endswith("pipeline.py")

    def test_notebook_is_valid_nbformat_with_compilable_cells(self, frame):
        """Every code cell of the notebook must compile on its own."""
        result = export({"scope": "pipeline", "format": "ipynb", "target": "revenue",
                         "task": "regression", **OPTIONS}, frame)
        notebook = json.loads(result["content"])

        assert notebook["nbformat"] == 4
        assert notebook["metadata"]["kernelspec"]["name"] == "python3"
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        assert len(code_cells) >= 6
        for cell in code_cells:
            compile("".join(cell["source"]), result["filename"], "exec")
        assert result["filename"].endswith(".ipynb")

    def test_export_rejects_an_unknown_scope(self, frame):
        with pytest.raises(ValueError, match="Choose what to export"):
            export({"scope": "everything", "format": "py"}, frame)

    def test_export_rejects_an_unknown_format(self, frame):
        with pytest.raises(ValueError, match="Python script"):
            export({"scope": "clean", "format": "docx"}, frame)

    def test_pipeline_export_needs_a_real_target(self, frame):
        with pytest.raises(ValueError, match="Choose a target column"):
            export({"scope": "pipeline", "format": "py", "target": "not_a_column"}, frame)
        with pytest.raises(ValueError, match="Choose a target column"):
            export({"scope": "pipeline", "format": "py"}, frame)

    def test_invalid_strategies_are_refused_before_any_work(self, frame):
        with pytest.raises(ValueError, match="missing-value strategy"):
            export({"scope": "clean", "format": "py", "missing": "guess"}, frame)
        with pytest.raises(ValueError, match="outlier strategy"):
            export({"scope": "clean", "format": "py", "outliers": "delete"}, frame)

    def test_file_names_name_the_dataset_and_the_stage(self, frame):
        cleaning = export({"scope": "clean", "format": "py", "name": "Q3 Sales.CSV", **OPTIONS}, frame)
        pipeline = export({"scope": "pipeline", "format": "ipynb", "name": "Q3 Sales.CSV",
                           "target": "category", **OPTIONS}, frame)
        assert cleaning["filename"] == "datapilot-q3-sales-cleaning.py"
        assert pipeline["filename"] == "datapilot-q3-sales-pipeline.ipynb"
        assert cleaning["mediaType"] == "text/x-python"
        assert pipeline["mediaType"] == "application/x-ipynb+json"
