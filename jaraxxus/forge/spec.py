"""Tool specification schema for the Forge pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class FunctionSpec:
    name: str
    description: str
    args: dict[str, str]           # {arg_name: type_hint_string}
    returns: str                    # Return type description


@dataclass
class ToolSpec:
    name: str
    description: str
    functions: list[FunctionSpec]
    dependencies: list[str] = field(default_factory=list)
    test_inputs: dict = field(default_factory=dict)
    expected_output_shape: dict = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    reference_docs: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "functions": [
                {"name": f.name, "description": f.description,
                 "args": f.args, "returns": f.returns}
                for f in self.functions
            ],
            "dependencies": self.dependencies,
            "test_inputs": self.test_inputs,
            "expected_output_shape": self.expected_output_shape,
            "constraints": self.constraints,
            "reference_docs": self.reference_docs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ToolSpec:
        functions = [
            FunctionSpec(
                name=f["name"], description=f["description"],
                args=f.get("args", {}), returns=f.get("returns", ""),
            )
            for f in d.get("functions", [])
        ]
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            functions=functions,
            dependencies=d.get("dependencies", []),
            test_inputs=d.get("test_inputs", {}),
            expected_output_shape=d.get("expected_output_shape", {}),
            constraints=d.get("constraints", []),
            reference_docs=d.get("reference_docs", ""),
        )


def validate_spec(spec: ToolSpec) -> list[str]:
    """Return list of validation error strings. Empty list = valid."""
    errors = []
    if not spec.name or not spec.name.strip():
        errors.append("Tool name must not be empty")
    if not spec.functions:
        errors.append("Tool must have at least one function")
    seen = set()
    for f in spec.functions:
        if f.name in seen:
            errors.append(f"Duplicate function name: {f.name}")
        seen.add(f.name)
    return errors
