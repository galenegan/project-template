# myproject

> One-sentence description of what this package does and why it exists.

---

## Overview

A short paragraph (2–4 sentences) expanding on the one-liner above. What
scientific problem does this address? What kind of data does it work with?
Who is the intended audience?

---

## Installation

```bash
# Clone and install in editable mode (recommended for development)
git clone https://github.com/yourname/myproject.git
cd myproject
pip install -e ".[dev]"
```

If you only need to *use* the package (not develop it):

```bash
pip install git+https://github.com/yourname/myproject.git
```

### Requirements

- Python $\ge$ 3.13
- Core dependencies are installed automatically (see `pyproject.toml`).

---

## Quick start

```python
import myproject

# Example code here that demonstrates using some core functionality
```

---

## Running tests

```bash
pytest                    # run all tests
pytest --cov=myproject    # with coverage report
```

---

## Contributing

1. Fork & clone the repo.
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Run tests before pushing: `pytest`
5. Open a pull request.

---

## Citation

If you use this software in published work, please cite:

```bibtex
@software{myproject,
  author  = {Your Name},
  title   = {myproject: A toolkit for [purpose]},
  year    = {2026},
  url     = {https://github.com/yourname/myproject},
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for
details.
