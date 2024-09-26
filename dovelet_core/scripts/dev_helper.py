import argparse
import subprocess
from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]


def checkout_branch(branch_name):
    ita_core_libs_dir = base_dir / "external_libs" / "ITACoreLibs"

    if not ita_core_libs_dir.exists():
        print(f"ITA Core Libs directory not found: {ita_core_libs_dir}")
        return

    print(f"Checking out branch {branch_name} in ITA Core Libs directory")

    subprocess.run(["git", "checkout", branch_name], cwd=ita_core_libs_dir, check=False)
    subprocess.run(
        ["git", "submodule", "foreach", "git", "checkout", branch_name],
        cwd=ita_core_libs_dir,
        check=False,
    )


def checkout_branch_ci(branch_name):
    ita_core_libs_dir = base_dir / "external_libs" / "ITACoreLibs"

    if not ita_core_libs_dir.exists():
        print(f"ITA Core Libs directory not found: {ita_core_libs_dir}")
        return

    print(f"Checking out branch {branch_name} in ITA Core Libs directory")

    def run_subprocess(command, cwd, description):
        print(description)
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
        if result.stderr:
            print(f"Error: {result.stderr}")
        else:
            print(f"Output: {result.stdout}")

    run_subprocess(
        ["git", "remote", "set-branches", "origin", "'*'"], ita_core_libs_dir, "Setting remote branches for origin"
    )
    run_subprocess(["git", "fetch", "--all"], ita_core_libs_dir, "Fetching all branches")
    run_subprocess(["git", "branch", "-a"], ita_core_libs_dir, "Debug: Listing all branches")
    run_subprocess(["git", "checkout", branch_name], ita_core_libs_dir, f"Checking out branch {branch_name}")

    run_subprocess(
        ["git", "submodule", "foreach", "git", "remote", "set-branches", "origin", "'*'"],
        ita_core_libs_dir,
        "Setting remote branches for submodules",
    )
    run_subprocess(
        ["git", "submodule", "foreach", "git", "fetch", "--all"],
        ita_core_libs_dir,
        "Fetching all branches for submodules",
    )
    run_subprocess(
        ["git", "submodule", "foreach", "git", "checkout", f"origin/{branch_name}"],
        ita_core_libs_dir,
        f"Checking out branch {branch_name} for submodules",
    )


def main():
    parser = argparse.ArgumentParser(description="Dovelet Core Development Helper")

    subparsers = parser.add_subparsers(title="subcommands", dest="subcommand", required=True)

    checkout_parser = subparsers.add_parser("checkout", help="Checkout a branch in ITA Core Libs")
    checkout_parser.add_argument(
        "branch_name",
        help="Branch name to checkout",
        type=str,
        choices=["master", "develop"],
    )

    checkout_parser = subparsers.add_parser("checkout_ci", help="Checkout a branch in ITA Core Libs in CI environment")
    checkout_parser.add_argument(
        "branch_name",
        help="Branch name to checkout",
        type=str,
        choices=["master", "develop"],
    )

    args = parser.parse_args()

    if args.subcommand == "checkout":
        checkout_branch(args.branch_name)
    elif args.subcommand == "checkout_ci":
        checkout_branch_ci(args.branch_name)


if __name__ == "__main__":
    main()
