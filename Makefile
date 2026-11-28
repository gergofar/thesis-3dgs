.PHONY: init setup-env extract clean test

# Which cameras the extractor saves AND colours the LiDAR from.
#   front   the one the training notebooks use (default)
#   front3  front + front-left + front-right
#   all     all five
# Widening this costs proportionally more disk and time, and gives the point cloud more
# coloured points. Override on the command line:  make extract CAMERAS=all
CAMERAS ?= front

init:
	uv sync

# Build a Linux environment in Docker, as the Waymo Open Dataset does not support macOS.
# The build context is the REPOSITORY ROOT, not src/data_extractor: the image needs
# libs/waymo_scene, the dataset contract it shares with the training code.
# The build-args bake the producing code's identity into the image; the extractor
# writes them into every manifest, so a dataset can name the implementation that
# made it (base image digest included — see the Dockerfile's FROM pin).
setup-env:
	@echo "Build a Linux environment for data extraction"
	docker build -f src/data_extractor/Dockerfile -t waymo_extractor \
		--build-arg GIT_COMMIT=$$(git rev-parse HEAD 2>/dev/null || echo unknown) \
		--build-arg GIT_DIRTY=$$([ -n "$$(git status --porcelain 2>/dev/null)" ] && echo true || echo false) \
		--build-arg BASE_IMAGE=$$(grep -o 'python:3.10-slim@sha256:[a-f0-9]*' src/data_extractor/Dockerfile | head -1) \
		.

# Extract data from data/waymo/raw. Overwrites data/waymo/processed.
extract:
	@echo "Extract data/waymo/raw -> data/waymo/processed (cameras: $(CAMERAS))"
	docker run --rm -v "$(PWD)/data:/app/data" waymo_extractor --cameras $(CAMERAS)

test:
	uv run pytest

# Clear every notebook's outputs. The tracked notebooks embed rendered Waymo imagery
# (rendering_technique_comp.ipynb alone is ~11 MB of it), and the Waymo terms restrict
# redistribution of dataset content. Run this before making the repository public —
# see NOTICE.md.
strip-notebooks:
	@uv run python -c "$$STRIP_NOTEBOOKS"

define STRIP_NOTEBOOKS
import json, glob
for path in sorted(glob.glob('notebooks/*.ipynb')):
    nb = json.load(open(path))
    n = 0
    for cell in nb['cells']:
        if cell.get('outputs'):
            n += len(cell['outputs'])
            cell['outputs'] = []
        if 'execution_count' in cell:
            cell['execution_count'] = None
    json.dump(nb, open(path, 'w'), indent=1)
    print(f'{path}: cleared {n} outputs')
endef
export STRIP_NOTEBOOKS

# Remove the processed data
clean:
	@echo "Remove all processed data from data/waymo/processed"
	rm -rf data/waymo/processed/*
