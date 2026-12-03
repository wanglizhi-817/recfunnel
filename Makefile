.PHONY: demo test lint clean

demo:
	PYTHONPATH=src python3 -m recfunnel all

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

lint:
	python3 -m ruff check src tests

clean:
	find artifacts -type f -delete 2>/dev/null || true
