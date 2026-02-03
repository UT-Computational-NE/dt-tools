# Minimal Twin Example

This example demonstrates the core `dt_tools` plug-and-play component system.

## Overview

The example implements a simple ideal gas density calculator using four components:

1. **TemperatureReader** - Converts Celsius to Kelvin
2. **PressureReader** - Converts bar to Pascals  
3. **IdealGasCalculator** - Computes density using the ideal gas law
4. **ResultFormatter** - Creates a summary report

## How It Works

### 1. Define Components

Each component extends `Component` and declares:
- `name`: Unique identifier
- `requires`: Set of context keys needed as input
- `provides`: Set of context keys produced as output
- `execute()`: The computation logic

```python
from dt_tools.core.component import Component
from dt_tools.core.context import Context

class MyComponent(Component):
    @property
    def name(self) -> str:
        return "my_component"
    
    @property
    def requires(self) -> set[str]:
        return {"input_a", "input_b"}
    
    @property
    def provides(self) -> set[str]:
        return {"output"}
    
    def execute(self, ctx: Context) -> None:
        # Read inputs from context
        a = ctx["input_a"]
        b = ctx["input_b"]
        
        # Write output to context
        ctx["output"] = a + b
```

### 2. Assemble the Twin

Components can be added in any order - the dependency resolver will determine the correct execution order:

```python
from dt_tools.core.twin import Twin

twin = Twin()
twin.add(ComponentC())  # Requires output from A and B
twin.add(ComponentA())  # No dependencies
twin.add(ComponentB())  # Requires output from A
```

### 3. Run the Simulation

Pass initial inputs and get the final context with all computed values:

```python
# Validate before running (optional but recommended)
execution_order = twin.validate({"initial_input": 0})
print(f"Execution order: {[c.name for c in execution_order]}")

# Run and get results
ctx = twin.run({"initial_input": 42})
print(ctx["final_output"])
```

## Error Handling

The resolver detects and reports:

- **Missing Keys**: Required inputs not provided by any component
- **Collisions**: Multiple components providing the same key
- **Cycles**: Circular dependencies between components

```python
from dt_tools.core.resolve import MissingKeysError, CollisionError, CycleError

try:
    twin.run(inputs)
except MissingKeysError as e:
    print(f"Missing: {e.missing}")
except CollisionError as e:
    print(f"Collisions: {e.collisions}")
except CycleError as e:
    print(f"Cycle: {e.cycle}")
```

## Running the Example

```bash
cd examples/00_minimal_twin
python run.py
```

Expected output:
```
==================================================
  dt_tools Minimal Example: Ideal Gas Calculator
==================================================

[1] Validating component graph...
    Execution order: ['pressure_reader', 'temperature_reader', 'gas_calculator', 'formatter']

[2] Running simulation...
  [TemperatureReader] 25.0°C -> 298.15K
  [PressureReader] 1.013 bar -> 101300.0 Pa
  [GasCalculator] Density = 1.1839 kg/m³

[3] Results:

========================================
  Gas Properties Report
========================================
  Temperature: 298.15 K
  Pressure:    101300 Pa
  Density:     1.1839 kg/m³
========================================
```
