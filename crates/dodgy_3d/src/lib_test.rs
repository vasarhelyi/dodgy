use super::*;

mod get_plane_for_neighbour_tests {
  use glam::Vec3;

  use super::*;

  macro_rules! assert_plane_eq {
    ($a: expr, $b: expr) => {{
      let a = $a;
      let b = $b;

      assert!(
        a.point.distance_squared(b.point) < 1e-5,
        "\n  left: {:?}\n right: {:?}",
        a,
        b
      );
      assert!(
        a.normal.distance_squared(b.normal) < 1e-5,
        "\n  left: {:?}\n right: {:?}",
        a,
        b
      );
    }};
  }

  #[test]
  fn velocity_projects_on_cutoff_sphere() {
    let position = Vec3::new(1.0, 2.0, 0.0);
    let radius = 2.0;

    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::ZERO,
      radius: radius - 1.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: position,
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let actual_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 1.0, /* time_step= */ 1.0,
    );
    // The agent's velocity projects directly onto the cut-off sphere. The
    // agent takes its half of the way there.
    assert_plane_eq!(
      actual_plane,
      Plane {
        point: position.normalize() * (position.length() - radius) * 0.5,
        normal: -position.normalize(),
      }
    );
  }

  #[test]
  fn velocity_projects_to_shadow() {
    let mut agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::new(1.0, 3.0, 0.0),
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: Vec3::new(2.0, 2.0, 0.0),
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let inside_shadow_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 1.0, /* time_step= */ 1.0,
    );
    assert_plane_eq!(
      inside_shadow_plane,
      Plane {
        point: Vec3::new(0.5, 3.0, 0.0),
        normal: Vec3::new(-1.0, 0.0, 0.0),
      }
    );

    agent.velocity = Vec3::new(10.0, -1.0, 0.0);

    let outside_shadow_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 1.0, /* time_step= */ 1.0,
    );
    assert_plane_eq!(
      outside_shadow_plane,
      Plane {
        point: Vec3::new(10.0, -0.5, 0.0),
        normal: Vec3::new(0.0, -1.0, 0.0),
      }
    );
  }

  #[test]
  fn head_on_velocity_projects_to_shadow() {
    let directions = [
      Vec3::X,
      Vec3::Y,
      Vec3::Z,
      -Vec3::Z,
      Vec3::new(1.0, -2.0, 3.0).normalize(),
    ];
    for direction in directions {
      let side = direction.any_orthonormal_vector();
      let neighbour = Agent {
        position: direction * 10.0,
        velocity: Vec3::ZERO,
        radius: 1.0,
        avoidance_responsibility: 0.0,
      };
      // The first speed is at the center of the cut-off sphere.
      for speed in [1.0, 1.5, 3.0] {
        for offset in [0.0, 1e-7, 1e-5, 1e-3, 1e-1] {
          let agent = Agent {
            position: Vec3::ZERO,
            velocity: direction * speed + side * offset,
            radius: 1.0,
            avoidance_responsibility: 1.0,
          };

          let plane = agent.get_plane_for_neighbour(
            &neighbour, /* time_horizon= */ 10.0,
            /* time_step= */ 1.0,
          );
          assert!((plane.normal.length() - 1.0).abs() < 1e-5, "{plane:?}");
          assert!(
            plane.signed_distance_to_plane(agent.velocity) < 0.0,
            "{plane:?}"
          );
          // The projected velocity just grazes the neighbour.
          let closest_distance =
            neighbour.position.cross(plane.point.normalize()).length();
          assert!((closest_distance - 2.0).abs() < 1e-3, "{closest_distance}");
        }
      }
    }
  }

  #[test]
  fn collision_uses_time_step() {
    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::ZERO,
      radius: 2.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: Vec3::new(2.0, 2.0, 0.0),
      velocity: Vec3::ZERO,
      radius: 2.0,
      avoidance_responsibility: 1.0,
    };

    let collision_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 1.0, /* time_step= */ 0.5,
    );
    assert_plane_eq!(
      collision_plane,
      Plane {
        point: (Vec3::new(1.0, 1.0, 0.0).normalize() * -8.0
          + Vec3::new(4.0, 4.0, 0.0))
          * 0.5,
        normal: Vec3::new(-1.0, -1.0, 0.0).normalize(),
      }
    );
  }

  #[test]
  fn no_collision_uses_time_horizon() {
    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: Vec3::new(2.0, 2.0, 0.0),
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let collision_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 2.0, /* time_step= */ 0.5,
    );
    assert_plane_eq!(
      collision_plane,
      Plane {
        point: (-Vec3::new(1.0, 1.0, 0.0).normalize()
          + Vec3::new(1.0, 1.0, 0.0))
          * 0.5,
        normal: Vec3::new(-1.0, -1.0, 0.0).normalize(),
      }
    );
  }

  #[test]
  fn uses_avoidance_responsibility() {
    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::new(1.5, 0.0, 0.0),
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: Vec3::new(4.0, 0.0, 0.0),
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 3.0,
    };

    let actual_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 2.0, /* time_step= */ 0.5,
    );
    assert_plane_eq!(
      actual_plane,
      Plane {
        point: Vec3::new(1.375, 0.0, 0.0),
        normal: Vec3::new(-1.0, 0.0, 0.0),
      }
    );
  }

  #[test]
  fn uses_avoidance_responsibility_also_outside_vo() {
    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::new(0.5, 0.0, 0.0),
      radius: 1.0,
      avoidance_responsibility: 1.0,
    };

    let neighbour = Agent {
      position: Vec3::new(4.0, 0.0, 0.0),
      velocity: Vec3::ZERO,
      radius: 1.0,
      avoidance_responsibility: 3.0,
    };

    let actual_plane = agent.get_plane_for_neighbour(
      &neighbour, /* time_horizon= */ 2.0, /* time_step= */ 0.5,
    );
    // The velocity is 0.5 away from the velocity obstacle, the agent takes a
    // quarter of that.
    assert_plane_eq!(
      actual_plane,
      Plane {
        point: Vec3::new(0.625, 0.0, 0.0),
        normal: Vec3::new(-1.0, 0.0, 0.0),
      }
    );
  }
}

mod compute_avoiding_velocity {
  use std::borrow::Cow;

  use glam::Vec3;

  use crate::{Agent, AvoidanceOptions};

  #[test]
  fn moves_apart_if_directly_on_top_of_each_other() {
    let agent = Agent {
      position: Vec3::ZERO,
      velocity: Vec3::ZERO,
      radius: 0.5,
      avoidance_responsibility: 1.0,
    };

    let avoiding_velocity = agent.compute_avoiding_velocity(
      &[Cow::Owned(agent.clone())],
      /* preferred_velocity= */ Vec3::ZERO,
      /* max_speed= */ 2.0,
      /* time_step= */ 0.01,
      &AvoidanceOptions { time_horizon: 1.0 },
    );

    // Agents will move in a random direction if they are perfectly on top of
    // one another.
    assert_ne!(avoiding_velocity, Vec3::ZERO);
  }

  #[test]
  fn goes_around_neighbour_exactly_in_the_way() {
    let directions =
      [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z, Vec3::new(1.0, -2.0, 3.0)];
    for direction in directions.map(Vec3::normalize) {
      let goal = direction * 20.0;
      let neighbour = Agent {
        position: direction * 10.0,
        velocity: Vec3::ZERO,
        radius: 1.0,
        avoidance_responsibility: 0.0,
      };
      let mut agent = Agent {
        position: Vec3::ZERO,
        velocity: Vec3::ZERO,
        radius: 1.0,
        avoidance_responsibility: 1.0,
      };
      let mut min_distance = f32::INFINITY;
      for _ in 0..1000 {
        agent.velocity = agent.compute_avoiding_velocity(
          &[Cow::Borrowed(&neighbour)],
          /* preferred_velocity= */
          (goal - agent.position).clamp_length_max(2.0),
          /* max_speed= */ 2.0,
          /* time_step= */ 0.1,
          &AvoidanceOptions { time_horizon: 3.0 },
        );
        agent.position += agent.velocity * 0.1;
        min_distance =
          min_distance.min(agent.position.distance(neighbour.position));
      }
      assert!(agent.position.distance(goal) < 0.1, "{direction} {agent:?}");
      assert!(min_distance > 1.99, "{direction} {min_distance}");
    }
  }

  #[test]
  fn agents_avoid_each_other_if_directly_head_on() {
    let directions =
      [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, -2.0, 3.0).normalize()];
    let center = Vec3::new(1.0, 2.0, 3.0);
    for direction in directions {
      let agent = Agent {
        position: center - direction * 5.0,
        velocity: direction,
        radius: 1.0,
        avoidance_responsibility: 1.0,
      };
      let other = Agent {
        position: center + direction * 5.0,
        velocity: -direction,
        ..agent.clone()
      };
      let compute = |agent: &Agent, other: &Agent| {
        agent.compute_avoiding_velocity(
          &[Cow::Borrowed(other)],
          /* preferred_velocity= */ agent.velocity,
          /* max_speed= */ 2.0,
          /* time_step= */ 0.01,
          &AvoidanceOptions { time_horizon: 10.0 },
        )
      };

      // The agents must pick opposite sides.
      let relative_position = other.position - agent.position;
      let relative_velocity = compute(&agent, &other) - compute(&other, &agent);
      let closest_distance =
        relative_position.cross(relative_velocity.normalize()).length();
      assert!((closest_distance - 2.0).abs() < 1e-3, "{closest_distance}");
    }
  }
}
