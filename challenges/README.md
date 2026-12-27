# FastBio Open

Anyone can start locally. A contributor chooses one or more challenges and copies a plain-text instruction into a coding agent, or follows the same steps by hand. A GitHub account is needed only for a public contribution.

## Two speed challenges per tool

Select a tool on [FastBio Open](https://jsaldk.github.io/fastbio/) or give an agent the [plain-text guide](https://jsaldk.github.io/fastbio/start.txt) plus one or several IDs, such as `ufasta-fast-exact` and `mmseqs-fast-pareto`.

- **Identical output** requires at least 1.10× the speed of the pinned FastBio revision and zero changed output bytes.
- **Pareto front** requires at least 1.50× and limits the largest absolute deviation in one preapproved continuous field to one millionth of its fixed scale. Keep decisions, IDs, thresholds and other fields exact. A discrete-only workload stays in the identical-output challenge.

Compare median paired speed ratios on at least seven interleaved runs. See [start.txt](start.txt) for repeatability and comparator rules. The catalog speedups use historical references. Results on the challenge board use the specified FastBio build.

## Optional practice

Read [start.txt](start.txt). With Python 3.8 or later, try the two practice games.

```sh
python3 starters.py
python3 starters.py cache-rush --seed 91
python3 starters.py echo-match --seed 91
```

Edit only a candidate in a local copy. Return the result, code, environment and raw counts. The public examples measure two synthetic exercises. They make no claim about scientific performance.

To submit a game, put the candidate function in a separate file under `entries/<id>/<handle>.py` at the FastBio repository root and include your instructions in the PR. For FastBio changes, submit the focused source or regression-test diff. Use `[challenge:<id>] short finding` as the PR title. Check for duplicate work first and do not post signup comments.

## Maintainers

The source lives in `challenges/` of jsaldk/fastbio. From the repository root, build without fetching anything. Use Python 3.11+ and Node 20+ for these checks.

```sh
python3 -B -m unittest discover -s challenges -p 'test_*.py'
python3 -B challenges/build.py --out dist
node challenges/test_app.cjs dist/index.html
python3 challenges/test_layout.py dist/index.html
```

The final command needs a working local Chrome. To preview, open `dist/index.html`. The two catalogs at the repository root drive the FastBio track and tool cards. Check headings, device rows and benchmark units when changing table structure. The three starter tasks are pinned to a specific source revision. Retire a resolved task or refresh the reference and goal in `featured()` when accepting its solution.

Publish only the contents of the generated directory at the root of `gh-pages`. The branch must be selected as the Pages source. Rebuild whenever the public catalog, site code, scoring policy or accepted results change. Use a fresh build directory. The public paths are `/`, `tools/`, `games/`, `#progress`, `start.txt`, `challenges.txt`, `starters.py` and `progress.json`, all relative to the project site. Link directly to a target with `#mmseqs-fast-exact` or `#mmseqs-fast-pareto`.

Keep the original authors and license notices with each tool. The included Barlow Condensed font subset is covered by [the SIL Open Font License](Barlow-OFL.txt). The illustration is original generated artwork.

## Independent review

The site build never imports submissions from the entries directory. Review the diff, use a separate isolated environment with no secrets to reproduce it, and compare the same versions and inputs. Rerun games on an additional fresh seed. Include the reviewer results, raw counts and commands in the reviewed PR. If choosing to grant credit, append a record to `verified.json` in a maintainer change after verification. The file is a JSON array with one record per PR.

Tool scores require the fields documented in [scoring.py](scoring.py). Use the tool slug for `id` and either `exact` or `pareto` for `lane`. Preserve the same benchmark label within a group. The scorer validates the speed and error thresholds, computes the non-dominated points and marks superseded results. A reviewer must independently verify each claim.

For a starter or practice entry use only these five fields.

- `id` is the published challenge ID.
- `by` is the contributor's GitHub handle without the at sign.
- `pr` is the positive integer PR number in jsaldk/fastbio.
- `date` is the ISO date of verification.
- `result` summarizes the before and after values, metric and comparison setup.

The progress page ranks handles by independently verified PR count and links the evidence. Each challenge also shows its own latest verified entry and history. Updating the catalog is a separate step. A reported speedup or a contribution count alone does not establish a new record. Never include private data, account credentials, internal artifacts or restricted benchmarks in this directory.
