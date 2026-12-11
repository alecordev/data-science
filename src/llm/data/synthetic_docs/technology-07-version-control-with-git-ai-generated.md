# Version Control with Git

Version control is a system that records changes to files over time so that you can recall earlier versions, compare changes and work with others without overwriting each other's work. Git, created by Linus Torvalds in 2005 to manage development of the Linux kernel, is now the most widely used version control tool in software development.

## A distributed system

Older systems such as Subversion kept the history on a central server. Git is **distributed**: every developer's copy, called a **repository**, contains the complete history. You can commit, browse history and create branches without a network connection. Services such as GitHub, GitLab and Bitbucket host shared repositories and add features like code review.

## The key concepts

- **Commit.** A snapshot of the project at a moment in time, with a message, an author and a pointer to its parent commit. Each commit is identified by a hash, a long string of hexadecimal characters.
- **Working tree.** The files you are editing.
- **Staging area (index).** A place where you prepare the next commit by choosing which changes to include.
- **Branch.** A movable name that points to a commit. Branches are cheap, so developers create one for each feature or fix.
- **HEAD.** A pointer to the commit or branch you currently have checked out.
- **Remote.** Another copy of the repository, usually on a server. By convention the main remote is called `origin`.

## A typical workflow

```bash
git clone https://example.org/team/project.git   # copy a repository
git switch -c fix-login-bug                       # create and move to a new branch
# ... edit files ...
git status                                        # see what has changed
git add login.py                                  # stage a file
git commit -m "Fix crash when password is empty"  # record a commit
git push -u origin fix-login-bug                  # share the branch
```

After review, the branch is merged into the main branch. Teams often use a pull request, also called a merge request, to discuss changes first.

## Merging and rebasing

**Merge** combines two lines of history, creating a merge commit if they have diverged. **Rebase** replays your commits on top of another branch, producing a straight history. Rebasing rewrites commits, so it should not be used on commits that others already have.

When two branches change the same lines, Git reports a **merge conflict**, and a person must decide which version to keep.

## Useful commands

- `git log --oneline --graph` shows history in compact form.
- `git diff` displays changes that are not yet committed.
- `git restore <file>` discards edits to a file.
- `git revert <commit>` creates a new commit that undoes an earlier one, which is safe for shared history.
- `git stash` temporarily sets aside uncommitted work.
- `git bisect` finds the commit that introduced a bug by binary search.

## Good habits

Write clear commit messages that explain why a change was made. Keep commits small and focused. Do not commit secrets such as passwords or API keys, and use a `.gitignore` file to exclude generated files. Large binary files are better handled with tools such as Git LFS. Learning Git takes practice, but a handful of commands covers most daily use.
