# How a CPU Executes Instructions

The central processing unit, or CPU, is the part of a computer that runs programs. At its core, a CPU repeats a simple loop billions of times per second: fetch an instruction, work out what it means, carry it out and store the result. The speed and cleverness with which modern chips do this explain much of what computers can do.

## Binary instructions

Programs written in languages such as Python or C are translated into **machine code**, a sequence of binary numbers that the processor understands. Each processor family has an **instruction set architecture**, or ISA, which defines the available operations. Common examples are x86-64, used in most desktop and laptop processors from Intel and AMD, and ARM, used in most phones and increasingly in laptops and servers.

An instruction might say: add the values in two registers, load a number from memory, compare two values, or jump to another place in the program if a condition holds.

## The main components

- **Registers.** A small number of very fast storage slots inside the CPU, holding the data currently in use.
- **Arithmetic logic unit (ALU).** The circuit that performs additions, subtractions, comparisons and logical operations.
- **Control unit.** Decodes instructions and directs the other parts.
- **Program counter.** A register that holds the address of the next instruction.
- **Caches.** Small, fast memory areas close to the CPU that store recently used data, because main memory is much slower than the processor.

## The classic cycle

1. **Fetch.** The CPU reads the instruction at the address in the program counter.
2. **Decode.** The control unit determines the operation and which registers or memory addresses are involved.
3. **Execute.** The ALU or another unit performs the operation.
4. **Write back.** The result is stored in a register or in memory, and the program counter advances.

## Making it faster

Early processors completed one instruction before starting the next. Modern ones use several techniques:

- **Pipelining.** Different stages for different instructions overlap, as on an assembly line.
- **Superscalar execution.** Several instructions are executed in the same clock cycle.
- **Out-of-order execution.** The processor reorders independent instructions to avoid waiting.
- **Branch prediction.** The CPU guesses which way a conditional jump will go and keeps working, discarding the work if it guessed wrongly.
- **Multiple cores.** A chip has several processing cores, each able to run its own thread of instructions.

## The memory hierarchy

Speed and size trade off. Registers are fastest but tiny. Level 1, 2 and 3 caches are progressively larger and slower. Then comes main memory, called RAM, and finally storage such as solid-state drives. Programs run faster when they reuse data that is already in the cache, which is why memory access patterns matter to performance engineers.

## Clock speed

The clock sets the rhythm of operations and is measured in gigahertz, billions of cycles per second. A higher number does not always mean a faster chip, because the work done per cycle and the number of cores also matter, and power use and heat limit how fast a chip can safely run.
