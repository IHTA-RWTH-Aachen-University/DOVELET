# Release instructions

First, change to the `main` branch:

```bash
git checkout main
```

Then pull the latest changes:

```bash
git pull
```

With the latest changes bump the version, so for example:

```bash
hatch run bump-my-version bump minor
```

Then push the changes to the repository:

```bash
git push --tags
```

... and your done.
