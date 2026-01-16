# Roadmap

This document outlines planned features and improvements for Hamilton Engine.

## v0.2.0 (In Progress)

- [x] Core graph representations
- [x] Exact solvers (DFS, B&B, Held-Karp)
- [x] Heuristic solvers (GA, SA, ACO, Tabu, ILS)
- [x] Basic visualization
- [ ] Better test coverage (currently ~60%)
- [ ] Performance profiling for large graphs

## v0.3.0 (Planned)

- [ ] GPU acceleration for genetic algorithm operations
- [ ] Parallel solver execution
- [ ] Interactive web-based visualization
- [ ] Support for directed graphs in TSP variants
- [ ] TSPLIB format import/export

## v0.4.0 (Future)

- [ ] Reinforcement learning based solver
- [ ] Integration with OR-Tools
- [ ] Cloud-based distributed solving
- [ ] Better documentation with tutorials

## Known Issues

- Memory usage spikes with graphs > 500 nodes in MCTS
- Held-Karp DP hits recursion limits on some systems
- Animation export occasionally drops frames

## Contributing

If you want to contribute to any of these, feel free to open an issue first to discuss!
