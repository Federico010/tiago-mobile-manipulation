#!/bin/bash

# Export dyanmic libraries and fastdds profile for booster_motion execution


# Export environment variables for MAXIMUS framework
export SPQR_CONFIG_ROOT=/app/maximus/config
export SPQR_BEHAVIOR_TREE_PATH=/app/maximus/behaviors

# Start supervisord to manage processes
/usr/bin/supervisord -n -c /etc/supervisor/conf.d/booster.conf
