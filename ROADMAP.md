# Roadmap

Things I want to add eventually. No promises on timeline lol

## v0.2.0 (working on it)

- [x] Core graph stuff
- [x] Exact solvers (DFS, B&B, Held-Karp)
- [x] Heuristic solvers (GA, SA, ACO, Tabu, ILS)
- [x] Basic visualization
- [ ] More tests (coverage is probably like 60% rn)
- [ ] Profile the slow parts for large graphs

## v0.3.0 (maybe)

- [ ] GPU stuff for genetic algorithm? would be cool
- [ ] Parallel solver execution
- [ ] Web-based visualization instead of matplotlib
- [ ] Directed graph support for TSP variants
- [ ] Parse TSPLIB format

## v0.4.0 (if I have time)

- [ ] Try RL-based solver (just curious)
- [ ] Hook into OR-Tools
- [ ] Distributed solving
- [ ] Better docs with actual tutorials

## Known bugs / issues

- Memory spikes with MCTS on graphs > 500 nodes
- Held-Karp might hit recursion limit on some systems (haven't fixed this yet)
- Animation export sometimes drops frames, not sure why

## Contributing

If you wanna help with any of this open an issue first so we can discuss
