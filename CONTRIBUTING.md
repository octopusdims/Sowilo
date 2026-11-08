# Contributing to Sowilo

Contributions, bug reports, and documentation improvements are welcome. For a
substantial change, describe the problem and proposed approach in an issue
before starting so that the scope can be discussed. Small, focused changes can
be proposed directly in a pull request.

## Report a problem

Search existing issues first. Include a short description, steps to reproduce,
the expected and actual results, and the Sowilo revision. For build or render
problems, include the operating system, compiler and version, backend, relevant
configuration options, and the complete error message. A minimal scene or command
that reproduces the problem is especially useful; remove private data before
sharing logs or assets.

## Set up and validate

Clone the repository and initialize its pinned submodules:

```sh
git clone --recurse-submodules https://github.com/octopusdims/Sowilo.git
cd Sowilo
```

See [the build guide](docs/build.md) for platform prerequisites, dependencies,
presets and offline builds. For example, on a supported platform, replace
`windows` below with `linux` or `macos` as appropriate:

```sh
cmake --preset windows
cmake --build --preset windows
ctest --preset windows
```

The test preset runs the host suite; GPU and window tests require suitable
hardware or a desktop session. Run the relevant additional tests for your change
and describe any tests you could not run. The [validation guide](docs/validation.md)
explains the test labels and extended checks.

## Prepare a change

- Keep pull requests focused and explain the problem, the approach, and how you
  validated it. Link any related issue and call out behavior or compatibility
  changes.
- Apply the repository's `.clang-format` to changed C++ files. Add or update
  tests when behavior changes, and update documentation when usage or contracts
  change.
- Put renderer behavior in Sowilo and generic compiler or runtime capabilities
  in Runes. Changes to the Runes submodule must be available to other contributors
  before a pull request updates its pinned revision.
- Retain source and license notices for imported code and assets. Do not include
  generated build files, render output, private data, or assets that cannot be
  shared. See [third-party notices](THIRD_PARTY.md).

Sowilo's own license has not yet been specified in this repository. Third-party
notices do not establish a license for the project itself; clarify licensing with
the maintainers before relying on permission to reuse or redistribute its code.
