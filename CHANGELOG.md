# ChangeLog

## 3.0.1

* mod support python version (above 3.10 -> above 3.11)
* mypy -> ty
* update lock file
* modify linting rules
* remove dependency for eval

## 3.0.0

* update Python API: `trim` now returns indices; remove `vsed`
* update README
* update CI Python version

## 2.2.2

* limit default seed
* mod readme (@ post1)

## 2.2.1

* bugfix of preprocess
* mod ci version
* poetry -> uv
* refactoring
* add annotation (@ post1)

## 2.2.0

* fix algorithm (<- BUG)
  * re-test all noise
* mod ci
  * add markdown lint
* mod editor setting
* add test target (SpeechBrain, WebRTC)
* mod dependency
* fix document (@ post1, post3)
* mod gitignore (@ post2)

## 2.1.1

* {White, pluse} noise test
* mod noise generator behavior
* mod ci (@ post1)

## 2.1.0

* mod parameter -> re-tested
  * mod test target
    * mod container for ci
* refactoring
* mod directory structure
* mod README
* mod dependency
* mod support python version

## 2.0.3

* re-tested

## 2.0.2

* Refactoring
* Update README
* Downgrade python version for development (@ post1)
* Modify ci (@ post1, post2)

## 2.0.1

* BugFix

## 2.0.0

* Add new algorism

## 1.4.3

* Modify color noise generator argument
* Modify GitLab CI

## 1.4.2

* Bugfix of WavLabHandler
* Modify readme

## 1.4.1

* Move poetry.lock file
* Modify readme
* Modify typing method
* Modify behavior of cli runner
* Modify directory structure
* Fix CHANGELOG (@ post1)
* Modify pipeline (@ post1)

## 1.4.0.post2

* Fix pipeline
* Move poetry.lock file

## 1.4.0.post1

* Modify readme

## 1.4.0

* hatchling -> poetry
* Support python version (3>= -> 3.10>=)
* remove "Lv" representation
* test/ -> tools/
* Redo test.py
* Other refactoring

## 1.3.1

* Refactoring

## 1.3.0

* Modify generation code of colored noise
  * numpy -> torch
  * Calculation results may differ starting with this release
  * Changed noise seed (constant -> time-based)
* Refactoring of test/test.py

## 1.2.1

* Refactoring
* Modify generation code of colored noise
  * Calculation results may differ starting with this release
* Add experimental support for numpy.typing
* Refine CI commands (modded more @ post1, post2)
* Refine pyproject.toml (modded more @ post1, post2, post3)
* Update requirements for test/
* Pin the pyenv environment (added @ post1)

## 1.2.0

* modify `vsed_debug` function

## 1.1.6.post1

* Modify readme

## 1.1.6

* Delete debug code

## 1.1.5

* Bugfix
* Modify readme
* Adjust ChangeLog

## 1.1.4.post1

* Modify readme

## 1.1.4

* Bugfix

## 1.1.3

* Bugfix (monaural only)

## 1.1.2

* Bugfix
* Process speed up↑↑

## 1.1.1

* Bugfix

## 1.1.0

* add function: trim
* add cli command: pysaten_trim

## 1.0.0.post4

* Add original of test code (MarbleNet)

## 1.0.0.post3

* Modify readme

## 1.0.0.post2

* Modify readme

## 1.0.0.post1

* Organising the commit log

## 1.0.0

* First Release
