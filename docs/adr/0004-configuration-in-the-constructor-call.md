# Configuration travels in the constructor call, not the state

A checkpoint saves a twin as two records: the constructor call that rebuilds each object, and the state each one has evolved since. A person can still edit an object's configuration after building it, such as `params.beta_eff.value = 0.0072`, and the live twin evaluates that edit at once. A checkpoint used to replay the arguments the object was first built with, so a restored twin came back running on different values from the live one (#143). A class now names its configuration in `configuration_attrs`, beside `state_attrs`, and the checkpoint writes the constructor call from those attributes as they are now. State stays what the twin evolves as it steps.

## Considered Options

- **Treat an edit as state**, by listing the edited attributes in `state_attrs`. This was rejected for two reasons. `restore_checkpoint` loads the state into a twin the caller built, so it would overwrite that caller's configuration with the file's. And a checkpoint gathers state only from the twin's top-level components and filters, so every owner of a parameter would have to pass `state_dict` down to it.
- **Make configuration read-only after construction**, so that the only way to change something is to reassign it. This was rejected because master already supports and tests editing a parameter in place (#134).
- **Override `checkpoint_args()` in each class.** This was rejected because the same few lines would repeat in every parameter class, and again in every owner of a parameter, and a new class could miss them.

## Consequences

- A subclass keeps its parent's `configuration_attrs` only while it shares the parent's constructor. A subclass with its own constructor is rebuilt from its own arguments, as before, unless it declares `configuration_attrs` itself.
- An edit skips the constructor's checks, so a checkpoint can save a configuration that the constructor rejects. Loading that checkpoint raises the constructor's error.
- A public attribute that the object reads only at construction is not configuration in this sense. Reassigning it changes nothing in the live twin, so it is left out of `configuration_attrs`.
- A thermal property is not configuration. A pin builds its property band from its materials once, so an edit after the pin is built would be read by the solve but not the band. A pin's stack, down to its properties, is fixed once the pin is built (#147, #148).
