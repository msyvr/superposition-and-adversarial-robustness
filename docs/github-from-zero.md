# GitHub from zero: the terminal (notebook-aware)

You'll be in a terminal for git and in Kaggle for GPU runs, so this covers both: the normal git loop, plus the habits that matter when code runs in notebooks. Ignore tutorials that open by generating SSH keys; you don't need them. We use the **GitHub CLI** (`gh`), which logs you in through your browser in one step and replaces keys and tokens entirely.

First, the mental model, in three sentences:

- The **repo** (`msyvr/iuha`) is the shared folder of our code, stored on GitHub.
- A **branch** is your own copy of it where you make changes without touching everyone else's work. `main` is the shared, working version; you never edit `main` directly.
- When your branch's changes are good, you open a **pull request** ("PR") to merge them into `main`, and one other team member reviews and approves it (self approval is fine when a review would be delayed, or for code that others won't run or use).

The whole loop is: branch, change files, commit, push, pull request.

## A 20-second terminal orientation

The terminal is a text box where you type a command and press Enter. You're always "in" one folder; commands act on that folder.

- `pwd` prints which folder you're in; `ls` (lowercase L, short for "list") lists what's in it; `cd name` goes into a folder; `cd ..` goes up one.

Open it: on a Mac, the **Terminal** app; on Windows, **Git Bash** (installed with git, below) so these commands match.

## One-time setup

1. **Accept the repo invite:** the email for the GitHub account you gave the mentor, or <https://github.com/msyvr/iuha> while logged in.
2. **Install git, the GitHub CLI and uv:**
   - Mac: [Homebrew](https://brew.sh), then `brew install git gh uv`.
   - Windows: [Git for Windows](https://git-scm.com/download/win), the [GitHub CLI](https://cli.github.com), and [uv](https://docs.astral.sh/uv/).
   - Check: `git --version`, `gh --version` and `uv --version` each print a version.
3. **Log in to GitHub (this replaces SSH keys and tokens entirely):**
   ```
   gh auth login
   ```
   Answer: **GitHub.com**, then **HTTPS**, then **Login with a web browser**. Copy the one-time code, press Enter, authorize in the browser. Done.
4. **Tell git who you are:**
   ```
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```
5. **Kaggle account.** All GPU runs happen on Kaggle's free GPUs. Make an account at <https://www.kaggle.com> if you don't have one, and verify your phone number in its settings. Kaggle turns on GPUs only for phone-verified accounts.

## Notebook hygiene: set this up before your first commit

Runs happen in Kaggle notebooks, and notebooks carry things that must not go into git. All of this is one-time setup.

1. **Strip notebook outputs automatically.** A committed notebook otherwise saves all its cell outputs (logs, printouts, occasionally a token) into git history, which is how secrets leak and how diffs become unreadable. Install `nbstripout` and set it as a filter on this repo, from inside your clone:
   ```
   uv tool install nbstripout
   nbstripout --install
   ```
   From then on, commits store the code cells, not their outputs. If the terminal says `nbstripout: command not found`, run `uv tool update-shell`, open a new terminal, and run `nbstripout --install` again.
2. **Keep the big files out of git.** Cached activations, model checkpoints and weights reach hundreds of megabytes, and git can never truly delete a file once it is committed. The repo's `.gitignore` already refuses `results/`, `states/`, `checkpoints/`, `*.pt`, `*.safetensors` and `*.npy`. Those files go to a private Kaggle dataset (below).

### What goes in the repo, and what does not

Nothing commits by itself. Git takes only what you `git add`.

**Goes in:** code, notebooks (with outputs stripped), and small text files that record what a run did: settings, sentence lists, direction files, results tables. Someone should be able to read those and know what happened.

**Stays out:** cached activations, model checkpoints, weights, anything measured in hundreds of megabytes. Those go to a private Kaggle dataset.

## Clone the repo

```
cd ~/Documents
gh repo clone msyvr/iuha
cd maar
uv sync
```

**Check:** run `ls` (lowercase L, short for "list") and it shows `README.md`, `src` and `docs`; `pwd` ends in `/iuha`; `uv run pytest` passes.

## The loop, once, with a tiny change

Do this now so the moves are familiar. Run from inside the `iuha` folder.

1. **Branch:**
   ```
   git switch -c yourname/hello
   ```
2. **Make a change.** Create `roll-call-yourname.txt` with one line: your name and your track (A, B, C or D, from the week 1 task list). Save it.
3. **See it:** `git status` (your file shows in red).
4. **Stage and commit:**
   ```
   git add -A
   git commit -m "roll call: yourname"
   ```
5. **Push:**
   ```
   git push -u origin yourname/hello
   ```
6. **Open a PR and ask a teammate to review it:**
   ```
   gh pr create --fill --reviewer their-github-username
   ```
   It prints a link. When they approve, merge it.

**Check:** the PR shows at <https://github.com/msyvr/iuha/pulls>.

## Running on Kaggle, and getting work back into the repo

Runs happen on Kaggle, so this is the route most work takes.

### Getting a notebook into the repo

Two downloads: the notebook, and the small files the run wrote.

1. File, **Download notebook**. That gives you the `.ipynb`.
2. In the notebook's **Output** panel, download the small files you want to keep: settings, results tables, direction files. They are whatever the run wrote to `/kaggle/working/`. Leave the caches and checkpoints.
3. Move both into your `iuha` clone.
4. Branch, `git add -A`, `git commit`, `git push`, `gh pr create --fill --reviewer ...`, as in the loop above.

`nbstripout` strips the notebook's cell outputs on commit, and `.gitignore` refuses the big files even if one slips into the folder.

### Big files go to a private Kaggle dataset

Cached activations, trained models and checkpoints go to a **private Kaggle dataset**, one per track. To make one from a run's output: on Kaggle, **Create, New Dataset**, choose the notebook's output files as the source, and keep it **private**. Share it with your teammates from the dataset's settings. A later notebook reads it by adding the dataset as an input (**Add Input** in the notebook's side panel); its files then appear under `/kaggle/input/`.

To add files from a later run to the same dataset, open the dataset and choose **New Version**, so later notebooks can pick the version they need.

### Do not upload files through the GitHub website

The "Add file, Upload files" button on github.com bypasses both protections above. Nothing runs locally, so `.gitignore` is never consulted and `nbstripout` never runs. A cache file or a notebook full of outputs lands in history and cannot be removed from it. If downloading and pushing fails, say so in the team channel.

### There is a direct Kaggle-to-GitHub link, and it is worth avoiding

File, Link to GitHub connects the two accounts, and saving a version then offers to commit it. For shared work it is the wrong trade: nothing local runs, so `nbstripout` and `.gitignore` are both skipped, and you would have to clear outputs and check for big files by hand before every save. Download and push from your clone instead.


## Day-to-day

Same loop every time, starting from an up-to-date `main`:

```
git switch main
git pull
git switch -c yourname/short-task-name
# ... edit code or notebooks ...
git add -A
git commit -m "clear message about what you did"
git push -u origin yourname/short-task-name
gh pr create --fill --reviewer their-github-username
```

- **Small branches, frequent commits:** one task per branch; commit each time a piece works.
- **Do not stop at the push.** A pushed branch is code nobody has been asked to look at. The pull request is what asks, and it is where comments attach to the lines they are about. Before opening it, run `uv run ruff check src tests` and `uv run pytest`, and fix anything they report.

## The five commands you'll actually use

| Command | What it does |
|---|---|
| `git status` | what's changed, and what branch you're on; run it whenever unsure |
| `git switch -c name` | make and move to a new branch (`git switch name` to move to an existing one) |
| `git add -A` then `git commit -m "..."` | save a checkpoint |
| `git push` | upload your branch |
| `gh pr create --fill` | open a pull request into `main` |

## If you get stuck

- **`git status` first, always.** Paste its output to the team channel if you're stuck.
- **"I can't push to main":** you're on `main`; make a branch first.
- **A notebook shows a huge diff of outputs:** `nbstripout` isn't installed in this clone; run the two commands under Notebook hygiene.
- Anything else: copy the exact command and the full error text into the team channel.
