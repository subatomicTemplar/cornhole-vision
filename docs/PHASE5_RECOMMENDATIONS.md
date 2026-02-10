# Phase 5 guide: expected values + shot recommendations

Recommendations require clean data.

## Data you need

- player identity
- bag ownership
- board state before the throw (occupancy map)
- terminal outcome of the throw
- (optional) shot type

## A practical first model

Build a grid over the board (e.g., 1-inch or 2-inch cells).

For each player:
- learn P(woody | aim cell, occupancy)
- learn P(holed | aim cell, occupancy)
- learn P(push-in | aim cell, occupancy)
- learn P(knock-off | aim cell, occupancy)

Then compute expected net points given cancellation scoring and current score differential.

## UX requirements

Always show:
- suggested aim zone
- why (probabilities / EV)
- confidence and sample size
- allow “ignore” and track outcomes anyway
