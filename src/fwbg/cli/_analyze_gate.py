"""Research gate helpers for descriptive ``fwbg analyze`` commands."""

import os
from pathlib import Path

from fwbg.api.workspace import get_research_dir
from fwbg.cli._analyze_phases import _file_symbol
from fwbg.research.analysis import prepare_analysis_config
from fwbg.research.runs import ResearchRun, run_gated


def check_analysis(args, config, files):
    """Run the shared research gate in check-only mode before any data is read."""
    research = ResearchRun(
        get_research_dir(create=False),
        f"check-analyze-{os.getpid()}",
        Path(args.output_dir).absolute(),
        args.research_id,
        args.note,
        reason=args.reason,
        check_only=True,
    )
    run_gated(
        research,
        lambda before_run: before_run(
            prepare_analysis_config(config),
            [_file_symbol(path) for path in files],
        ),
    )
    raise SystemExit(0)
