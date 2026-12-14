(*
  Structured Text interface for coupled sampled control.
  This file is uncompiled. FB_Example*, ST_Example* and the adapter methods
  require target implementations. The numerical projection is provided
  separately as a C kernel tested on a host computer. A separate exact-rational
  binary32 predicate is implemented in runtime/verified_guard.py.

  Plant: x_next = A*x + diag(b)*u + w, ABS(w_i) <= W_i.
  A is the complete coupled matrix. The raw information box must contain the
  true plant state at the intended physical commit epoch. The established
  invariant-domain premise starts with x0 in X and accepted transitions.
  Intersect outward raw endpoint bounds with X, retain endpoints L,H, and
  verify nonemptiness and H-L <= 2*R before using the box. A rounded midpoint
  and radius are not assumed to preserve that containment at the boundary.

  For L=m-r, H=m+r, every row uses:
    lower_i = (-(A*m)_i + (ABS(A)*r)_i
               - rho_i*ABS(L_i) - eta_i + W_i) / b_i;
    upper_i = (-(A*m)_i - (ABS(A)*r)_i
               + rho_i*ABS(H_i) + eta_i - W_i) / b_i.
  Parameter fields are explicit exact stored values or physical enclosures.
  The arithmetic adapter computes an upper enclosure of lower_i and a lower
  enclosure of upper_i. It rounds the capped lower bound upward, the upper
  bound downward, and the budget downward to the selected command format.
  It validates the final binary32 command bits with an outward sum of
  gamma_upper_i*ABS(u_i), including the complete shared budget.
  The reference handles subnormals explicitly. The output adapter must preserve
  the checked values or revalidate any conversion/flush-to-zero result.

  Exact equality can leave a singleton action with no binary32 value.
  Uniform finite-precision admission therefore needs an admitted tightened
  nominal contract with reserved row, cap and resource quantisation margins.

  A fallback is accepted only after the full current coupled predicate
  and resource budget pass. A failed check inhibits a new unverified
  command and requests a separately justified plant response.
*)

PROGRAM PRG_CoupledControlTask_Sketch
VAR
    ContractManager    : FB_ExampleAcceptedContract;
    StateProvider      : FB_ExampleSoundIntervalAtCommit;
    BoundaryNormaliser : FB_ExampleVerifiedDomainIntersection;
    ModelRegistry      : FB_ExampleProposalModelRegistry;
    AIMailbox          : FB_ExampleBoundedAIMailbox;
    ProposalValidator  : FB_ExampleProposalPacketValidator;
    CoupledSelector    : FB_ExampleCoupledProjectionCandidate;
    ArithmeticGuard    : FB_ExampleVerifiedBinary32Guard;
    FrameBuilder       : FB_ExampleImmutableActionFrame;
    CommitMailbox      : FB_ExampleAtomicCommitMailbox;

    PhysicalContract   : ST_ExampleCoupledPhysicalContract;
    RawState           : ST_ExampleRawEndpointEnclosures;
    CurrentState       : ST_ExampleVerifiedEndpointBox;
    AISnapshot         : ST_ExampleImmutableAISnapshot;
    Candidate          : ST_ExampleAIProposal;
    Selection          : ST_ExampleCandidateVector;
    Decision           : ST_ExampleVerifiedJointDecision;
    Frame              : ST_ExampleCheckedActionFrame;

    CommitEpoch        : ULINT;
    NowMonotonic       : ULINT;
    LastConsumedRequest : ULINT;
    CandidateReady     : BOOL;
    NormalisedInformationValid : BOOL;
    CommitFramePublished : BOOL;
    InhibitNewCommit   : BOOL;
    PlantFaultRequested : BOOL;
END_VAR

(* The trusted loader checks the offline certificate, identity and
   numerical configuration independently of the proposal mailbox. *)
ContractManager.ReadAcceptedManifest(Contract => PhysicalContract);

(* At a scan boundary, activate a staged proposal model only after its
   dimensions, units and feature/output schema match the approved ABI.
   A,b,W,X,rho,eta,R,gamma,U and the shared budget remain unchanged. *)
ModelRegistry.TryActivateCompatibleStagedModel();

(* StateProvider includes sensor error and evolution under the previously
   applied command up to physical commit. Its guarantee must cover the
   complete checked deadline. The transition model covers the hold period. *)
StateProvider.ReadForCommit(
    PlannedCommitEpoch := CommitEpoch,
    Now := NowMonotonic,
    Contract := PhysicalContract,
    State => RawState,
    Snapshot => AISnapshot);

(* StateDomainEstablished is supplied by the initial-state and accepted-
   transition argument. Clipping alone cannot establish that premise.
   The numerical implementation retains exact/outward endpoints, including
   raw endpoint-conversion error, and checks width without a rounded m,r step. *)
BoundaryNormaliser.IntersectRawBox(
    RawState := RawState,
    Contract := PhysicalContract,
    DomainEstablished := ContractManager.StateDomainEstablished,
    PlannedCommitEpoch := CommitEpoch,
    CurrentState => CurrentState,
    Valid => NormalisedInformationValid);

(* Bounded nonblocking exchange with the local neural proposer. Late or
   absent results are handled by the guard. The control task owns actuator
   access, the physical contract and the current-state record. *)
AIMailbox.TrySubmit(Snapshot := AISnapshot,
                   ModelEpoch := ModelRegistry.ActiveEpoch);
AIMailbox.TryRead(Proposal => Candidate, Ready => CandidateReady);

ProposalValidator.Check(
    Present := CandidateReady,
    Proposal := Candidate,
    ExpectedModelEpoch := ModelRegistry.ActiveEpoch,
    ExpectedInterfaceHash := ModelRegistry.InterfaceHash,
    LastConsumedRequest := LastConsumedRequest);

(* A projection or regularised selector supplies an arbitrary candidate.
   Its arithmetic is not the final acceptance boundary. *)
CoupledSelector.FormCandidate(
    Enable := NormalisedInformationValid,
    Contract := PhysicalContract,
    CurrentState := CurrentState,
    HasProposal := CandidateReady AND ProposalValidator.Valid,
    Proposal := Candidate,
    FixedBisections := UINT#24,
    Selection => Selection);

(* The complete quantised vector is checked together. The guard must verify:
     - accepted physical contract and matching epoch;
     - outward raw-box intersection, exact width limits and commit validity;
     - enclosed coupled row bounds and inward command-format caps;
     - finite final binary32 values within the inward row intervals;
     - outward demand with upper resource weights <= inward budget;
     - candidate or minimum-magnitude fallback passing this entire predicate.
   The reference API is prepare/verify_action/select_action in verified_guard.py.
   Current-state validity is evaluated independently of proposal age.
   FullPredicateVerified concerns the encoded action that will be committed. *)
ArithmeticGuard.ValidateQuantisedOrMinimum(
    Enable := NormalisedInformationValid,
    Contract := PhysicalContract,
    CurrentState := CurrentState,
    HasCandidate := Selection.Ready,
    Candidate := Selection,
    NumericalProfile := PhysicalContract.NumericalProfile,
    Decision => Decision);

InhibitNewCommit := NOT Decision.FullPredicateVerified;
PlantFaultRequested := InhibitNewCommit;
CommitFramePublished := FALSE;

IF Decision.FullPredicateVerified THEN
    FrameBuilder.Create(
        ActionBits := Decision.ActionBits,
        ContractEpoch := PhysicalContract.Epoch,
        ParameterEnclosureHash := PhysicalContract.ParameterEnclosureHash,
        NumericalProfileHash := Decision.NumericalProfileHash,
        InformationBoundsHash := CurrentState.BoundsHash,
        StateEpoch := CurrentState.Epoch,
        CommitEpoch := CommitEpoch,
        ValidUntil := CurrentState.ValidUntil,
        DecisionIdentity := Decision.Identity,
        Frame => Frame);

    (* Atomically publish the entire immutable frame to the commit owner. *)
    CommitMailbox.TryPublish(Frame := Frame, Published => CommitFramePublished);
END_IF;

IF CandidateReady AND ProposalValidator.Valid THEN
    LastConsumedRequest := Candidate.RequestId;
END_IF;

(* A failed handoff inhibits the new command and requests fault handling. *)
IF Decision.FullPredicateVerified AND NOT CommitFramePublished THEN
    InhibitNewCommit := TRUE;
    PlantFaultRequested := TRUE;
END_IF;

END_PROGRAM


PROGRAM PRG_SoleCommitOwner_Sketch
VAR
    CommitMailbox      : FB_ExampleAtomicCommitMailbox;
    CommitGate         : FB_ExampleAtomicEpochDeadlineGate;
    AcceptedFrame      : ST_ExampleCheckedActionFrame;
    FrameReady         : BOOL;
    GrantPhysicalWrite : BOOL;
    InhibitNewCommit   : BOOL;
    PlantFaultRequested : BOOL;
    ExpectedContractEpoch : ULINT;
    ExpectedCommitEpoch : ULINT;
    NowMonotonic       : ULINT;
END_VAR

(* Both program adapters must refer to the same shared mailbox. *)
CommitMailbox.TryRead(Frame => AcceptedFrame, Ready => FrameReady);

(* Epoch, immutable-frame identity, deadline and acceptance are one atomic
   operation with respect to the sole output owner. The final adapter must
   include the bounded I/O delay through actual physical actuation and match
   the parameter-enclosure and numerical-profile identities. *)
CommitGate.CheckAndReserve(
    Present := FrameReady,
    Frame := AcceptedFrame,
    ExpectedContractEpoch := ExpectedContractEpoch,
    ExpectedCommitEpoch := ExpectedCommitEpoch,
    Now := NowMonotonic,
    Grant => GrantPhysicalWrite);

InhibitNewCommit := NOT GrantPhysicalWrite;
PlantFaultRequested := InhibitNewCommit;

(* The target output adapter applies the granted encoded action here, subject to
   its validity deadline. Expiry, epoch change or cancellation revokes the
   reservation. This interface contains no physical output call.

   The applied values must equal the checked binary32 values. Additional
   scaling, saturation, quantisation or subnormal flushing requires validation
   of the resulting values; actuator uncertainty belongs in the plant envelope.

   An absent grant inhibits the unverified action and requests the plant's
   fault response. Safety during zero input, held input or software halt
   requires a justified plant-specific transition and timing model. *)

END_PROGRAM
