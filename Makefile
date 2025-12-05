# Makefile for running tests

.PHONY: help install pytorch tf all clean

PYTHON ?= python
PIP ?= $(PYTHON) -m pip

REQ = requirements.txt

help:
	@echo "Usage:"
	@echo "  make install        # Install python dependencies from requirements.txt"
	@echo "  make pytorch        # Run the pytorch cuda tests"
	@echo "  make tf             # Run the tensorflow cuda tests"
	@echo "  make all            # Run all above tests"

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r $(REQ)

pytorch:
	$(PYTHON) pytorch_test.py

tf:
	$(PYTHON) tensorflow_test.py

all: pytorch tf

clean:
	@echo "No intermediate files to clean"

