#!/usr/bin/env python3
import json
from collections.abc import Mapping, Sequence

from ..machines import Machine, ParamSpec, guess_machine
from ..programs import NONE, Program
from ..util.data import ExecutionParams
from . import base_wrapper


def main(
        program: type[Program],
        machine: Machine,
        input_file: str = "input.json",
        output_file: str = "output.csv",
        repeats: int = 1,
        program_args: Sequence[str] | None = None,
        param_specs: Mapping[str, ParamSpec] | None = None,
    ):
    with open(input_file, encoding="utf-8") as f:
        data = json.load(f)
    params = ExecutionParams.from_dict(machine, data)
    result = base_wrapper.prepare_and_execute(
        machine, program, params, program_args, repeats=repeats, param_specs=param_specs
    )

    ks, vs = zip(*result.items(), strict=True)
    header = ",".join(ks)
    content = ",".join(f'{v}' for v in vs)

    with open(output_file, "w") as f:
        f.write(f"{header}\n{content}\n")


if __name__ == "__main__":
    program = NONE
    machine = guess_machine()
    print(f"Running on {machine.name}")
    main(program, machine)
